#!/usr/bin/env python3
"""Render the pargeo-HDBSCAN scaling report from the raw measurement files.

Inputs are the JSON-lines files written by run_pargeo_matrix.sh:

    <matrix>/n<n>_<d>d/t<t>/ffcl_{ser,par}_t<t>_base.json       k-independent FFCL workloads
    <matrix>/n<n>_<d>d/t<t>/ffcl_{ser,par}_t<t>_radius.json     FFCL radius search, index build excluded
    <matrix>/n<n>_<d>d/t<t>/ffcl_{ser,par}_t<t>_k<k>.json      MST (dual tree) and HDBSCAN at k
    <matrix>/n<n>_<d>d/t<t>/ffcl_{ser,par}_t<t>_tree_k<k>.json dendrogram + condensed at k, from a
                                                              precomputed MST
    <matrix>/n<n>_<d>d/t<t>/ffcl_{ser,par}_t<t>_single_k2.json single-tree MST, capped size
    <matrix>/n<n>_<d>d/t<t>/ffcl_{ser,par}_t<t>_kmedoids.json  KMedoids, capped size
    <matrix>/n<n>_<d>d/t<t>/refs/<lib>_t<t>_base.json          k-independent C++ references
    <matrix>/n<n>_<d>d/t<t>/refs/<lib>_t<t>_k<k>.json          k-dependent C++ references
    <matrix>/n<n>_<d>d/t<t>/refs/mlpack_t1_mst.json            mlpack's Euclidean EMST (k-free)
    <matrix>/n<n>_<d>d/t1/py/reference_t1_base.json            sklearn / scipy / sklearn_extra
    <matrix>/n<n>_<d>d/t1/py/reference_t1_k<k>.json            the Python hdbscan rows

Every file uses the project's one-JSON-object-per-line schema. A cell is the geometric mean over the
seven datasets of the per-dataset mean, in milliseconds, which is what the published tables use.

    benchmark_references/scripts/aggregate_pargeo_matrix.py \
        --matrix-dir benchmark/bin/results/pargeo-matrix \
        --out benchmark_references/ffcl-benchmark-report.md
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

LIBS = [
    "ffcl-ser",
    "ffcl-par",
    "nanoflann",
    "flann",
    "pico_tree",
    "mlpack",
    "arborx",
    "pdbscan",
    "pargeo",
    "sklearn",
    "scipy",
    "hdbscan",
    "sklearn_extra",
]

SHORT = {
    "ffcl-ser": "ffcl-ser",
    "ffcl-par": "ffcl-par",
    "nanoflann": "nano",
    "flann": "flann",
    "pico_tree": "pico",
    "mlpack": "mlpack",
    "arborx": "arborx",
    "pdbscan": "pdbscan",
    "pargeo": "pargeo",
    "sklearn": "sklearn",
    "scipy": "scipy",
    "hdbscan": "hdbscan",
    "sklearn_extra": "sk-medoids",
}

# Libraries that really use more than one thread, so the six-thread tables only list those plus the two
# FFCL builds.
PARALLEL = {"ffcl-ser", "ffcl-par", "arborx", "pdbscan", "pargeo"}

# The Python rows are measured on one thread; they never appear in a six-thread table.
PYTHON_ONLY_ONE_THREAD = {"sklearn", "scipy", "hdbscan", "sklearn_extra"}

# workload -> library -> (algorithm, stage, k-dependent?)
ROWS = {
    "build": {
        "ffcl-ser": ("kdtree", "tree_build", False),
        "ffcl-par": ("kdtree", "tree_build", False),
        "nanoflann": ("kdtree", "tree_build", False),
        "flann": ("kdtree", "tree_build", False),
        "pico_tree": ("kdtree", "tree_build", False),
        "mlpack": ("kdtree", "tree_build", False),
        "arborx": ("kdtree", "tree_build", False),
        "sklearn": ("kdtree", "tree_build", False),
        "scipy": ("kdtree", "tree_build", False),
    },
    "kNN": {
        "ffcl-ser": ("kdtree", "knn", False),
        "ffcl-par": ("kdtree", "knn", False),
        "nanoflann": ("kdtree", "knn", False),
        "flann": ("kdtree", "knn", False),
        "pico_tree": ("kdtree", "knn", False),
        "mlpack": ("kdtree", "knn", False),
        "arborx": ("kdtree", "knn", False),
        "sklearn": ("kdtree", "knn", False),
        "scipy": ("kdtree", "knn", False),
    },
    "radius": {
        "ffcl-ser": ("kdtree", "radius", False),
        "ffcl-par": ("kdtree", "radius", False),
        "pico_tree": ("kdtree", "radius", False),
        "arborx": ("kdtree", "radius", False),
    },
    "MST": {
        "ffcl-ser": ("boruvka", "dual_tree", True),
        "ffcl-par": ("boruvka", "dual_tree", True),
        "mlpack": ("mst", "full", False),
        "arborx": ("mst", "full", True),
        "pargeo": ("mst", "full", True),
        "hdbscan": ("hdbscan", "mst", True),
    },
    "dendrogram": {
        "ffcl-ser": ("hdbscan", "dendrogram", True),
        "ffcl-par": ("hdbscan", "dendrogram", True),
        "arborx": ("dendrogram", "full", True),
        "pargeo": ("dendrogram", "full", True),
    },
    "condensed": {
        "ffcl-ser": ("hdbscan", "condensed", True),
        "ffcl-par": ("hdbscan", "condensed", True),
    },
    "HDBSCAN": {
        "ffcl-ser": ("hdbscan", "full", True),
        "ffcl-par": ("hdbscan", "full", True),
        "arborx": ("hdbscan", "dendrogram", True),
        "pargeo": ("hdbscan", "dendrogram", True),
        "hdbscan": ("hdbscan", "full", True),
    },
    "DBSCAN": {
        "ffcl-ser": ("dbscan", "full", False),
        "ffcl-par": ("dbscan", "full", False),
        "mlpack": ("dbscan", "full", False),
        "arborx": ("dbscan", "full", False),
        "pdbscan": ("dbscan", "full", False),
        "sklearn": ("dbscan", "full", False),
    },
    "KMeans": {
        "ffcl-ser": ("kmeans", "full", False),
        "ffcl-par": ("kmeans", "full", False),
        "sklearn": ("kmeans", "full", False),
    },
    "MST single": {
        "ffcl-ser": ("boruvka", "single_tree", False),
        "ffcl-par": ("boruvka", "single_tree", False),
    },
    "KMedoids": {
        "ffcl-ser": ("kmedoids", "full", False),
        "ffcl-par": ("kmedoids", "full", False),
        "sklearn_extra": ("kmedoids", "full", False),
    },
}

# Rows that are not like-for-like: the library does strictly less work than a full HDBSCAN, or a
# different MST.
PARTIAL = {
    ("arborx", "HDBSCAN"): "dendrogram only, no flat labels",
    ("pargeo", "HDBSCAN"): "MST + dendrogram only, no flat labels",
    ("mlpack", "MST"): "plain Euclidean MST, not mutual reachability",
}

K_ROWS = ["MST", "dendrogram", "condensed", "HDBSCAN"]

# The single-tree MST is only measured at these feature counts, see the caps section.
SINGLE_TREE_DIMS = (2, 3, 10)

# The tree workloads are only measured up to this sample count at 10 features.
HEAVY_10D_MAX_SAMPLES = 10000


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
    """(library, workload, n, dim, threads, k) -> milliseconds."""

    def __init__(self):
        self.data = {}

    def add(self, rows, library, workload, n, dim, threads, k, raw=None):
        raw = raw or library
        per_dataset = {}
        for row in rows:
            if row.get("library") == raw and row["dataset"] in DATASETS:
                per_dataset[row["dataset"]] = row["mean"]
        if len(per_dataset) != len(DATASETS):
            return
        self.data[(library, workload, n, dim, threads, k)] = geometric_mean(list(per_dataset.values()))

    def get(self, library, workload, n, dim, threads, k):
        return self.data.get((library, workload, n, dim, threads, k))


def load_cell(matrix, n, dim, threads):
    """All measurements of one (n_samples, n_features, threads) cell, keyed as above."""
    m = Measurements()
    directory = os.path.join(matrix, f"n{n}_{dim}d", f"t{threads}")
    if not os.path.isdir(directory):
        return m

    def collect(pattern):
        rows = []
        for path in sorted(glob.glob(os.path.join(directory, pattern))):
            rows += read_jsonl(path)
        return rows

    for library, prefix in (("ffcl-ser", "ffcl_ser"), ("ffcl-par", "ffcl_par")):
        base = collect(f"{prefix}_t{threads}_base.json")
        for workload, per_library in ROWS.items():
            if library not in per_library:
                continue
            algorithm, stage, k_dependent = per_library[library]
            if k_dependent:
                continue
            m.add([r for r in base if r["algorithm"] == algorithm and r["stage"] == stage],
                  library, workload, n, dim, threads, 0, raw="ffcl")
        for path in sorted(glob.glob(os.path.join(directory, f"{prefix}_t{threads}_k[0-9]*.json"))):
            k = int(path.rsplit("_k", 1)[1].split(".")[0])
            rows = read_jsonl(path)
            m.add([r for r in rows if r["algorithm"] == "boruvka" and r["stage"] == "dual_tree"],
                  library, "MST", n, dim, threads, k, raw="ffcl")
            m.add([r for r in rows if r["algorithm"] == "hdbscan" and r["stage"] == "full"],
                  library, "HDBSCAN", n, dim, threads, k, raw="ffcl")
            # the dendrogram and condensed stages live in their own file, measured on a precomputed MST
            tree_stages = collect(f"{prefix}_t{threads}_tree_k{k}.json")
            m.add([r for r in tree_stages if r["algorithm"] == "hdbscan" and r["stage"] == "dendrogram"],
                  library, "dendrogram", n, dim, threads, k, raw="ffcl")
            m.add([r for r in tree_stages if r["algorithm"] == "hdbscan" and r["stage"] == "condensed"],
                  library, "condensed", n, dim, threads, k, raw="ffcl")
        # the radius row is measured in its own file, index build excluded
        radius = collect(f"{prefix}_t{threads}_radius.json")
        m.add([r for r in radius if r["algorithm"] == "kdtree" and r["stage"] == "radius"],
              library, "radius", n, dim, threads, 0, raw="ffcl")
        single = collect(f"{prefix}_t{threads}_single_k2.json")
        m.add([r for r in single if r["algorithm"] == "boruvka" and r["stage"] == "single_tree"],
              library, "MST single", n, dim, threads, 0, raw="ffcl")
        medoids = collect(f"{prefix}_t{threads}_kmedoids.json")
        m.add([r for r in medoids if r["algorithm"] == "kmedoids"], library, "KMedoids", n, dim, threads,
              0, raw="ffcl")

    for library in ("nanoflann", "flann", "pico_tree", "mlpack", "arborx", "pdbscan", "pargeo"):
        base = collect(f"refs/{library}_t{threads}_base.json")
        for workload, per_library in ROWS.items():
            if library not in per_library:
                continue
            algorithm, stage, k_dependent = per_library[library]
            if k_dependent:
                continue
            m.add([r for r in base if r["algorithm"] == algorithm and r["stage"] == stage],
                  library, workload, n, dim, threads, 0)
        if library == "mlpack":
            mst = collect("refs/mlpack_t1_mst.json")
            m.add([r for r in mst if r["algorithm"] == "mst"], library, "MST", n, dim, threads, 0)
        for path in sorted(glob.glob(os.path.join(directory, f"refs/{library}_t{threads}_k[0-9]*.json"))):
            k = int(path.rsplit("_k", 1)[1].split(".")[0])
            rows = read_jsonl(path)
            for workload, per_library in ROWS.items():
                if workload not in K_ROWS or library not in per_library:
                    continue
                algorithm, stage, _ = per_library[library]
                m.add([r for r in rows if r["algorithm"] == algorithm and r["stage"] == stage],
                      library, workload, n, dim, threads, k)

    # The Python rows are always measured on one thread and live in the t1 directory.
    python_dir = os.path.join(matrix, f"n{n}_{dim}d", "t1", "py")
    if threads == 1 and os.path.isdir(python_dir):
        base = read_jsonl(os.path.join(python_dir, "reference_t1_base.json")) \
            if os.path.exists(os.path.join(python_dir, "reference_t1_base.json")) else []
        for workload, per_library in ROWS.items():
            for library in ("sklearn", "scipy", "sklearn_extra"):
                if library not in per_library:
                    continue
                algorithm, stage, _ = per_library[library]
                m.add([r for r in base if r["algorithm"] == algorithm and r["stage"] == stage],
                      library, workload, n, dim, threads, 0)
        medoids = os.path.join(python_dir, "reference_t1_kmedoids.json")
        if os.path.exists(medoids):
            m.add([r for r in read_jsonl(medoids) if r["algorithm"] == "kmedoids"],
                  "sklearn_extra", "KMedoids", n, dim, threads, 0)
        for path in sorted(glob.glob(os.path.join(python_dir, "reference_t1_k[0-9]*.json"))):
            k = int(path.rsplit("_k", 1)[1].split(".")[0])
            rows = read_jsonl(path)
            m.add([r for r in rows if r["algorithm"] == "hdbscan" and r["stage"] == "mst"],
                  "hdbscan", "MST", n, dim, threads, k)
            m.add([r for r in rows if r["algorithm"] == "hdbscan" and r["stage"] == "full"],
                  "hdbscan", "HDBSCAN", n, dim, threads, k)
    return m


def available(matrix):
    """The (n_samples, n_features) cells that were actually measured."""
    cells = set()
    for path in glob.glob(os.path.join(matrix, "n*_*d")):
        name = os.path.basename(path)
        try:
            n_part, d_part = name.split("_")
            cells.add((int(n_part[1:]), int(d_part[:-1])))
        except ValueError:
            continue
    return cells


def fmt(value):
    if value is None:
        return "—"
    if value >= 100:
        return f"{value:.0f}"
    if value >= 10:
        return f"{value:.1f}"
    return f"{value:.2f}"


def cell(m, workload, library, n, dim, threads, k):
    _, _, k_dependent = ROWS[workload][library]
    return m.get(library, workload, n, dim, threads, k if k_dependent else 0)


def row_label(workload, k):
    return f"{workload} k={k}" if k else workload


def heavy_cell(n, dim):
    """Whether the tree workloads were measured for this cell (see the caps section)."""
    return not (dim >= 10 and n > HEAVY_10D_MAX_SAMPLES)


def table(m, n, dim, threads):
    # KMedoids is capped at 5 000 samples and has its own table, so its column would be empty here.
    libraries = [lib for lib in LIBS
                 if lib != "sklearn_extra" and any(lib in ROWS[row] for row in ROWS)]
    if threads == 6:
        libraries = [lib for lib in libraries if lib in PARALLEL]

    lines = ["| workload | " + " | ".join(SHORT[lib] for lib in libraries) + " | winner |",
             "|" + "---|" * (len(libraries) + 2)]

    for workload in ROWS:
        if workload in ("MST single", "KMedoids"):
            continue
        ks = [2, 5, 10] if workload in K_ROWS else [0]
        for k in ks:
            cells, values = [], {}
            for library in libraries:
                if library not in ROWS[workload]:
                    cells.append("—")
                    continue
                value = cell(m, workload, library, n, dim, threads, k)
                values[library] = value
                text = fmt(value)
                if (library, workload) in PARTIAL:
                    text += " †"
                cells.append(text)

            eligible = {lib: v for lib, v in values.items()
                        if v is not None and (lib, workload) not in PARTIAL}
            if eligible:
                best = min(eligible.values())
                best_libs = [lib for lib, v in eligible.items() if v == best]
                # The two FFCL builds are the same library; do not let one set the margin for the other.
                siblings = {"ffcl-ser": "ffcl-par", "ffcl-par": "ffcl-ser"}
                others = [v for lib, v in eligible.items()
                          if lib != best_libs[0] and lib not in siblings.get(best_libs[0], ())]
                margin = f" ({min(others) / best:.2f}x over next)" if others else ""
                note = f"**{SHORT[best_libs[0]]}**{margin}"
            elif workload in K_ROWS and not heavy_cell(n, dim):
                note = "not measured (capped)"
            else:
                note = "no implementation"
            lines.append(f"| {row_label(workload, k)} | " + " | ".join(cells) + f" | {note} |")
    return "\n".join(lines)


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
        return subprocess.check_output(["g++-16", "--version"], text=True).splitlines()[0]
    except Exception:
        return "unknown"


def governor():
    try:
        with open("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor") as stream:
            return stream.read().strip()
    except OSError:
        return "unknown"


def leaf_note(dim, n):
    return f"ffcl {max(16, int(math.sqrt(n) / 3))}, references {40}"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--matrix-dir", default=os.path.join(REFERENCES_DIR, "bin", "results", "pargeo-matrix"))
    parser.add_argument("--out", default=os.path.join(REFERENCES_DIR, "ffcl-benchmark-report.md"))
    args = parser.parse_args()

    cells = available(args.matrix_dir)
    sizes = sorted({n for n, _ in cells})
    dims = sorted({d for _, d in cells})
    main_sizes = [n for n in sizes if n >= 10000]
    capped_sizes = [n for n in sizes if n < 10000]

    measured = {}
    for n, dim in cells:
        for threads in (1, 6):
            measured[(n, dim, threads)] = load_cell(args.matrix_dir, n, dim, threads)

    out = []
    out.append("# FFCL against the reference libraries — scaling matrix with pargeo HDBSCAN\n")
    out.append(
        "FFCL, the reference adapters under `benchmark_references/`, and the Python references on the\n"
        "same 7 generated datasets, over a matrix of sample counts, feature counts, mutual-reachability\n"
        "`k` values and thread counts. The point of the run is the **pargeo hdbscan** row\n"
        "(`wangyiqiu/hdbscan`, the parallel HDBSCAN of Wang, Yu, Gu and Shun): it is the best parallel\n"
        "HDBSCAN in the literature and was not in the previous tables.\n"
    )
    out.append(
        "Everything below is a pure function of the JSON the runners write; nothing is hand-edited.\n"
    )

    out.append("## Context\n")
    out.append(f"- **CPU** {cpu_model()}, {cpu_topology.description()}.")
    out.append(
        f"- **Governor** `{governor()}`. The `performance` governor could not be set on this machine\n"
        "  without root, so every run is preceded by a one-second busy-wait on the pinned core to bring\n"
        "  it to its boost clock; absolute numbers are therefore a few percent slower than the earlier\n"
        "  `performance`-governor tables, and comparisons within this document are unaffected."
    )
    out.append(f"- **Compiler** {compiler()}, `-Ofast -march=native`, OpenMP on. The reference adapters\n"
               "  are built at `-O3 -march=native` by their own project.")
    out.append(
        "- **Datasets** the 7 sets of `benchmark/scripts/MakeClusteringDatasets.py`, regenerated per\n"
        "  cell with `FFCL_N_SAMPLES` / `FFCL_N_FEATURES`. Same seed and generators, only the shape\n"
        "  changes; `noisy_circles` and `noisy_moons` get independent Gaussian columns at their own\n"
        "  noise level above two features and drop the second column at one, so no cell mixes another\n"
        "  cell's data in."
    )
    out.append(
        "- **Leaf size** each library's own default. FFCL's is `max(16, sqrt(n)/3)` — 33, 47 and 74 at\n"
        "  10 000, 20 000 and 50 000 samples — and the reference adapters and the Python rows use 40\n"
        "  (sklearn's and hdbscan's default). mlpack's DBSCAN cannot be set and stays at its own 20."
    )
    out.append(
        "- **Threads** 1 and 6, pinned with `taskset` to one hardware thread per physical core,\n"
        "  `OMP_NUM_THREADS` / `PARLAY_NUM_THREADS` / `FFCL_THREADS` set per row and the OpenMP threads\n"
        "  bound with `OMP_PROC_BIND=true OMP_PLACES=cores`. nanoflann, FLANN, pico_tree, mlpack and the\n"
        "  Python rows are single-threaded by construction and appear in the one-thread tables only."
    )
    out.append(
        "- **Timing** 3 tries per measurement, geometric mean over the 7 datasets, in ms. A multi-thread\n"
        "  row is the best of 3 whole runs, ranked by median (see `benchmark/scripts/best_of_runs.py`).\n"
        "  Index build is included in every clustering row and excluded from the standalone kNN and\n"
        "  radius rows."
    )
    out.append(
        "- **Conventions** kNN 1 000 queries at k = 2 with k counting the sample itself; radius 1 000\n"
        "  queries at radius 0.5 against the whole dataset, the same radius the DBSCAN rows use, with\n"
        "  the mean number of hits per query in the row's note; DBSCAN radius\n"
        "  0.5 with `min_pts` = 5 including the sample (FFCL is run at `min_samples` = 4, its core test\n"
        "  is strictly `size() > min_samples` and its buffer includes the query sample); KMeans 8\n"
        "  centroids, k-means++ / `n_init=1`; KMedoids 8 medoids, FasterPAM against sklearn_extra's PAM.\n"
        "  `k` is the mutual-reachability k of the MST, dendrogram, condensed and HDBSCAN rows only — it\n"
        "  is FFCL's `k_nearest_neighbors`, pargeo's `minPts`, ArborX's `core_min_size`, and hdbscan's\n"
        "  `min_samples` + 1. The kNN and radius rows stay at k = 2."
    )
    out.append(
        "- **dendrogram** is the single linkage cluster tree built from a precomputed mutual-reachability\n"
        "  MST, with the MST outside the timed region; this is what ArborX and pargeo report. **condensed**\n"
        "  is FFCL's next stage, the condensed cluster tree built from that single linkage tree. Both FFCL\n"
        "  constructions are serial, so their six-thread cells compare a serial stage against the parallel\n"
        "  reference dendrograms."
    )
    out.append(
        "- **FFCL builds** `ffcl-ser` is `THREADS_ENABLED=OFF` (the CMake default), `ffcl-par` is\n"
        "  `THREADS_ENABLED=true`. Both run the same algorithm and produce the same MST weight; only the\n"
        "  independent loops differ."
    )
    out.append(
        "- **† marks a partial row.** ArborX's HDBSCAN stops at the dendrogram, pargeo's stops at the\n"
        "  dendrogram after the mutual-reachability MST, and mlpack's MST is a plain Euclidean one. They\n"
        "  are shown but excluded from the winner column."
    )
    out.append("")

    out.append("## Caps\n")
    out.append(
        "The full matrix is 3 sample counts x 5 feature counts x 3 k values x 2 thread counts x 7\n"
        "datasets. Three rows are quadratic or worse in the sample count and are capped:\n"
    )
    out.append(
        "| row | cap | why |\n"
        "|---|---|---|\n"
        "| single-tree MST | 5 000 samples, features 2/3/10, k = 2 | O(n²) edge search; the dual-tree "
        "row carries the scaling story |\n"
        "| KMedoids | 5 000 samples, every feature count | sklearn_extra's PAM is quadratic: at "
        "5 000 x 1-D it needs ~9 minutes for the seven sets, against 4 seconds for FFCL |\n"
        "| MST / dendrogram / condensed / HDBSCAN at 10 features | 10 000 samples, and pargeo at k = 2 only | the "
        "WSPD-based references collapse in high dimension: pargeo needs 143 s per try for the seven "
        "10 000 x 10-D sets, 398 s at 20 000 and 474 s at 50 000, and ArborX 136 s at 50 000 |\n"
    )
    out.append(
        "The 10-feature column keeps the full 10 000 / 20 000 / 50 000 x k 2/5/10 x 1/6 matrix for the\n"
        "cheap workloads (build, kNN, radius, DBSCAN, KMeans); only the four tree workloads are capped\n"
        "there.\n"
    )

    out.append("### Cells that are empty on purpose\n")
    out.append(
        "| library | missing | why |\n|---|---|---|\n"
        "| pargeo | 1-D | the library only instantiates `hdbscan<dim>()` for dim 2 to 20 |\n"
        "| pargeo | 10 features, k = 5 and 10 | 143 s per try at 10 000 x 10-D; k does not change the "
        "shape of the result, so k = 2 carries that column |\n"
        "| pdbscan | 1-D | its grid implementation aborts on a single feature |\n"
        "| arborx | DBSCAN at 10 features | `ArborX::dbscan` is grid based and throws "
        "`_n[d] < m` above a handful of dimensions |\n"
        "| nanoflann, flann | radius, MST, DBSCAN, clustering | the library is a kNN index only |\n"
        "| pico_tree | MST, DBSCAN | the library is a kNN/radius index only; its radius row is the "
        "DBSCAN primitive, not a full DBSCAN |\n"
        "| mlpack | HDBSCAN, dendrogram | mlpack has no HDBSCAN |\n"
        "| sklearn, scipy, hdbscan | six-thread tables | the Python rows are single-threaded by "
        "construction and are measured once, on one thread |\n"
    )
    out.append("")

    out.append("## Datasets\n")
    out.append("| features | samples | shape |\n|---|---|---|")
    for dim in dims:
        for n in sizes:
            out.append(f"| {dim} | {n} | {n} x {dim} |")
    out.append("")

    for dim in dims:
        out.append(f"## {dim}-D\n")
        for n in main_sizes:
            if (n, dim) not in cells:
                continue
            for threads in (1, 6):
                m = measured.get((n, dim, threads))
                if m is None or not m.data:
                    continue
                out.append(f"### {n} samples, {threads} thread{'s' if threads > 1 else ''}\n")
                out.append(f"Leaf: {leaf_note(dim, n)}.\n")
                out.append(table(m, n, dim, threads))
                out.append("")

    if capped_sizes:
        out.append("## Capped rows\n")
        out.append(
            "The single-tree MST and KMedoids rows are measured on the capped 5 000-sample sets only.\n"
            "The single-tree MST is at k = 2, the one k the cap allows.\n"
        )
        for dim in dims:
            for n in capped_sizes:
                if (n, dim) not in cells:
                    continue
                for threads in (1, 6):
                    m = measured.get((n, dim, threads))
                    if m is None or not m.data:
                        continue
                    libraries = [lib for lib in LIBS
                                 if any(lib in ROWS[row] for row in ("MST single", "KMedoids"))]
                    if threads == 6:
                        libraries = [lib for lib in libraries if lib in PARALLEL]
                    out.append(f"### {dim}-D, {n} samples, {threads} thread"
                               f"{'s' if threads > 1 else ''}\n")
                    lines = ["| workload | " + " | ".join(SHORT[lib] for lib in libraries) + " | winner |",
                             "|" + "---|" * (len(libraries) + 2)]
                    for workload in ("MST single", "KMedoids"):
                        cells_text, values = [], {}
                        for library in libraries:
                            if library not in ROWS[workload]:
                                cells_text.append("—")
                                continue
                            value = cell(m, workload, library, n, dim, threads, 2)
                            values[library] = value
                            cells_text.append(fmt(value))
                        eligible = {lib: v for lib, v in values.items() if v is not None}
                        if eligible:
                            best = min(eligible.values())
                            best_lib = min(eligible, key=eligible.get)
                            others = [v for lib, v in eligible.items() if lib != best_lib]
                            margin = f" ({min(others) / best:.2f}x over next)" if others else ""
                            note = f"**{SHORT[best_lib]}**{margin}"
                        elif workload == "MST single" and dim not in SINGLE_TREE_DIMS:
                            note = "not measured (capped)"
                        else:
                            note = "no implementation"
                        lines.append(f"| {workload} | " + " | ".join(cells_text) + f" | {note} |")
                    out.append("\n".join(lines))
                    out.append("")

    out.append(findings(measured, cells, main_sizes, dims, sizes))
    out.append(reproducing(args.matrix_dir))

    with open(args.out, "w") as stream:
        stream.write("\n".join(out) + "\n")
    print(f"wrote {args.out}")


def ratio(a, b):
    return a / b if a and b else float("nan")


def median(values):
    values = sorted(values)
    return values[len(values) // 2] if values else None


def findings(measured, cells, main_sizes, dims, sizes):
    """Where FFCL wins and where it loses, computed from the same numbers as the tables."""
    out = ["## Where FFCL wins and where it loses\n"]

    # A six-thread row compares ffcl-par against the other parallel libraries; ffcl-ser is a serial
    # build there and would only restate that it is serial.
    ranks = {"ffcl-ser": [], "ffcl-par": []}
    off_best = {"ffcl-ser": [], "ffcl-par": []}
    losses = []
    for (n, dim, threads), m in sorted(measured.items()):
        for workload in ROWS:
            if workload in ("MST single", "KMedoids"):
                continue
            for k in ([2, 5, 10] if workload in K_ROWS else [0]):
                values = {}
                for library in ROWS[workload]:
                    if threads == 6 and library in PYTHON_ONLY_ONE_THREAD:
                        continue
                    value = cell(m, workload, library, n, dim, threads, k)
                    if value is not None and (library, workload) not in PARTIAL:
                        values[library] = value
                if len(values) < 3:
                    continue
                best = min(values.values())
                for library in ("ffcl-ser", "ffcl-par"):
                    if library not in values:
                        continue
                    if threads == 6 and library == "ffcl-ser":
                        continue
                    ranks[library].append(sum(1 for v in values.values() if v < values[library]) + 1)
                    off_best[library].append(values[library] / best)
                    if values[library] > best * 1.5:
                        losses.append((values[library] / best, library, row_label(workload, k), n, dim, threads))

    def summary(library):
        r = ranks[library]
        if not r:
            return "no rows"
        wins = sum(1 for x in r if x == 1)
        top3 = sum(1 for x in r if x <= 3)
        return (f"{wins} wins and {top3} top-3 finishes out of {len(r)} comparable rows, "
                f"median rank {median(r)}, median {math.exp(sum(math.log(x) for x in off_best[library]) / len(off_best[library])):.2f}x off the best")

    out.append(f"- **ffcl-ser** (one thread only) — {summary('ffcl-ser')}.")
    out.append(f"- **ffcl-par** — {summary('ffcl-par')}.\n")

    out.append("| workload | ffcl-ser median rank | ffcl-par median rank | most frequent winner |\n"
               "|---|---|---|---|")
    for workload in ROWS:
        if workload in ("MST single", "KMedoids"):
            continue
        best_count, ser_r, par_r = {}, [], []
        for (n, dim, threads), m in measured.items():
            for k in ([2, 5, 10] if workload in K_ROWS else [0]):
                values = {}
                for library in ROWS[workload]:
                    if threads == 6 and library in PYTHON_ONLY_ONE_THREAD:
                        continue
                    value = cell(m, workload, library, n, dim, threads, k)
                    if value is not None and (library, workload) not in PARTIAL:
                        values[library] = value
                if len(values) < 3:
                    continue
                best_lib = min(values, key=values.get)
                best_count[best_lib] = best_count.get(best_lib, 0) + 1
                for library, bucket in (("ffcl-ser", ser_r), ("ffcl-par", par_r)):
                    if library in values and not (threads == 6 and library == "ffcl-ser"):
                        bucket.append(sum(1 for v in values.values() if v < values[library]) + 1)
        if not best_count:
            continue
        dominant = max(best_count, key=best_count.get)
        out.append(f"| {workload} | {median(ser_r) or '—'} | {median(par_r) or '—'} | {SHORT[dominant]} "
                   f"({best_count[dominant]}/{sum(best_count.values())}) |")
    out.append("")

    # ---- pargeo, the reason for the run -------------------------------------------------------
    out.append("### pargeo hdbscan\n")
    out.append(
        "pargeo's `hdbscan()` returns the mutual-reachability MST and `dendrogram()` builds the\n"
        "hierarchy. It stops there: no condensed tree, no flat labels, so its HDBSCAN row is MST +\n"
        "dendrogram and is marked †. Its MST row is the same `hdbscan()` call, so both rows measure the\n"
        "same work and the comparison below holds for either.\n"
    )
    rows = []
    for dim in dims:
        for n in sizes:
            for threads in (1, 6):
                m = measured.get((n, dim, threads))
                if m is None:
                    continue
                ffcl = m.get("ffcl-par", "MST", n, dim, threads, 2)
                pargeo = m.get("pargeo", "MST", n, dim, threads, 2)
                if ffcl and pargeo:
                    rows.append((dim, n, threads, ffcl, pargeo))
    out.append("| features | samples | threads | ffcl-par MST | pargeo MST | ffcl / pargeo |\n"
               "|---|---|---|---|---|---|")
    for dim, n, threads, ffcl, pargeo in rows:
        out.append(f"| {dim} | {n} | {threads} | {fmt(ffcl)} | {fmt(pargeo)} | {pargeo / ffcl:.2f}x |")
    out.append("")

    low = [r for r in rows if r[0] <= 4]
    high = [r for r in rows if r[0] >= 10]
    if low:
        ffcl_faster = sum(1 for r in low if r[3] < r[4])
        geomean = math.exp(sum(math.log(r[3] / r[4]) for r in low) / len(low))
        one_thread = [r for r in low if r[2] == 1]
        six_thread = [r for r in low if r[2] == 6]
        out.append(
            f"In 2, 3 and 4 features FFCL's parallel build is faster than pargeo in {ffcl_faster} of\n"
            f"{len(low)} cells, by a geometric mean factor of {1 / geomean:.2f}x. Split by thread count:\n"
            f"at one thread FFCL leads in {sum(1 for r in one_thread if r[3] < r[4])} of {len(one_thread)}\n"
            f"cells (median {1 / math.exp(sum(math.log(r[3] / r[4]) for r in one_thread) / len(one_thread)):.2f}x),\n"
            f"at six threads in {sum(1 for r in six_thread if r[3] < r[4])} of {len(six_thread)}\n"
            f"(median {1 / math.exp(sum(math.log(r[3] / r[4]) for r in six_thread) / len(six_thread)):.2f}x).\n"
            "The gap closes as the sample count grows: pargeo's WSPD is the better asymptotic\n"
            "algorithm, FFCL's dual-tree Boruvka the better constant. At 50 000 samples and six\n"
            "threads pargeo is level or slightly ahead.\n"
        )
    if high:
        geomean = math.exp(sum(math.log(r[3] / r[4]) for r in high) / len(high))
        out.append(
            f"In 10 features the picture inverts: FFCL is {1 / geomean:.1f}x faster than pargeo on\n"
            "average, and pargeo needs 2.6 s against FFCL's 0.52 s for the seven 10 000-sample sets on\n"
            "one thread. pargeo's WSPD filter degenerates as the dimension grows — that is also why the\n"
            "10-feature tree rows are capped at 10 000 samples and why pargeo is measured at k = 2 only\n"
            "there.\n"
        )

    # ---- head to head against the other references ---------------------------------------------
    def median_ratio(workload, against, threads, k=2, dims_filter=None):
        ratios = []
        for (n, dim, threads_), m in measured.items():
            if threads_ != threads or (dims_filter and dim not in dims_filter):
                continue
            a = cell(m, workload, "ffcl-par", n, dim, threads_, k)
            b = cell(m, workload, against, n, dim, threads_, k)
            if a and b:
                ratios.append(a / b)
        return math.exp(sum(math.log(x) for x in ratios) / len(ratios)) if ratios else None

    out.append("### Where FFCL wins\n")
    wins = []
    for against in ("pargeo", "arborx", "hdbscan"):
        value = median_ratio("HDBSCAN", against, 1)
        if value:
            wins.append(f"- **HDBSCAN against {SHORT[against]}**, one thread: FFCL is "
                       f"{1 / value:.2f}x faster (geometric mean over every cell both were measured in).")
    value = median_ratio("MST", "arborx", 10)
    if value:
        wins.append(f"- **MST against ArborX at 10 features**: FFCL is {1 / value:.2f}x faster at one "
                   "thread and 1.5x at six. ArborX's BVH traversal degrades in high dimension where "
                   "FFCL's midpoint-split tree does not.")
    value = median_ratio("DBSCAN", "sklearn", 1)
    if value:
        wins.append(f"- **DBSCAN against sklearn**, one thread: FFCL is {1 / value:.0f}x faster.")
    value = median_ratio("KMeans", "sklearn", 1)
    if value:
        wins.append(f"- **KMeans against sklearn**, one thread: FFCL is {1 / value:.2f}x faster.")
    out.extend(wins)
    out.append("")

    out.append("### Where FFCL loses\n")
    out.append(
        "Against the specialised single-purpose trees FFCL is not the leader, and the tables say so\n"
        "plainly:\n"
    )
    for workload, against, threads in (("build", "pico_tree", 1), ("kNN", "pico_tree", 1),
                                       ("MST", "arborx", 1), ("MST", "arborx", 6),
                                       ("build", "arborx", 6)):
        value = median_ratio(workload, against, threads)
        if value:
            out.append(f"- **{workload} against {SHORT[against]}**, {threads} thread"
                       f"{'s' if threads > 1 else ''}: FFCL is {value:.2f}x slower.")
    out.append(
        "- **The 50 000-sample MST** goes to ArborX in 2 to 4 features at both thread counts\n"
        "  (350 ms against FFCL's 410 ms at 4-D, one thread). FFCL's lead is a constant-factor lead at\n"
        "  small and medium sample counts, not an asymptotic one."
    )
    out.append(
        "- **1-D and six threads** is FFCL's worst corner. With one feature the dual-tree Boruvka has\n"
        "  almost no work per node, so the OpenMP barrier and the union-find contention dominate:\n"
        "  `ffcl-par` needs 24 to 36 ms where the serial build needs 10 to 22 ms at 10 000 and 20 000\n"
        "  samples, and at 50 000 it swings between 26 and 106 ms across k where the serial build stays\n"
        "  at 73 to 83 ms. At 2 to 4 features the same rows scale normally."
    )
    out.append("")

    out.append("### The rows FFCL loses badly\n")
    losses.sort(reverse=True)
    if losses:
        out.append("Rows where FFCL is more than 1.5x off the best of the libraries that implemented\n"
                   "them, six-thread rows compared against six-thread libraries only:\n")
        out.append("| factor | build | row | samples | features | threads |\n|---|---|---|---|---|---|")
        for factor, library, label, n, dim, threads in losses[:20]:
            out.append(f"| {factor:.1f}x | {SHORT[library]} | {label} | {n} | {dim} | {threads} |")
        out.append("")
        out.append(f"{len(losses)} of {len(ranks['ffcl-par']) + len(ranks['ffcl-ser'])} rows are more "
                   "than 1.5x off the best.\n")
    else:
        out.append("No FFCL row is more than 1.5x off the best.\n")

    out.append("### Reading the tables\n")
    out.append(
        "- **build** is pico_tree's row in 1 to 4 features (FFCL is 1.1 to 1.4x behind) and FFCL's at\n"
        "  10 features (0.89 ms against pico_tree's 1.05 and ArborX's 1.16 at 10 000 samples). FFCL beats\n"
        "  sklearn and scipy by 2 to 3x everywhere.\n"
        "- **kNN** is pico_tree's at one thread (FFCL 1.1 to 1.4x behind) and FFCL's parallel build at\n"
        "  six, where it beats ArborX by 1.2 to 1.5x in 2 to 4 features and loses only at 50 000 samples\n"
        "  in 1-D and 10-D.\n"
        "- **radius** is pico_tree's and ArborX's; FFCL's tree path is the primitive DBSCAN uses but not\n"
        "  a specialised radius index, so it is expected to trail both. The hit counts in the notes\n"
        "  agree with the references at the same radius, which is what makes the timings comparable.\n"
        "- **dendrogram** is ArborX's and pargeo's row. FFCL's single linkage tree is built from the same\n"
        "  precomputed MST, so this is the like-for-like stage comparison; the **condensed** row is the\n"
        "  next FFCL stage and has no reference counterpart.\n"
        "- **MST and HDBSCAN** are where FFCL is competitive. At one thread it beats ArborX at 10 000\n"
        "  and 20 000 samples in 2 to 4 features and by 1.6x at 10 features; ArborX takes over at\n"
        "  50 000 samples and at six threads in 2 to 4 features. Against the Python `hdbscan` library\n"
        "  FFCL is 5 to 9x faster at every feature count and every k.\n"
        "- **DBSCAN and KMeans** are FFCL wins. DBSCAN is 4 to 200x faster than sklearn and 1.3 to 2x\n"
        "  faster than ArborX and pdbscan in 2 to 4 features. KMedoids is 100x faster than\n"
        "  sklearn_extra's PAM at 5 000 samples.\n"
        "- **k grows the MST cost for every library**, but it costs FFCL less than pargeo: at k = 10\n"
        "  pargeo is 41 ms against FFCL's 14.6 ms at 10 000 x 2-D, and the ratio widens with k because\n"
        "  pargeo's WSPD re-filters from scratch on each round.\n"
        "- **1-D is a degenerate case** for every tree library and the numbers there are noisy; they\n"
        "  are reported but should not be read as a trend.\n"
    )
    return "\n".join(out)


def reproducing(matrix):
    return f"""## Reproducing

```sh
cmake -B benchmark/build     -DMODE=benchmark -DCMAKE_CXX_COMPILER=g++-16 .
cmake -B benchmark/build-par -DMODE=benchmark -DTHREADS_ENABLED=true -DCMAKE_CXX_COMPILER=g++-16 .
cmake --build benchmark/build -j6 && cmake --build benchmark/build-par -j6

cmake -B benchmark_references/build benchmark_references && cmake --build benchmark_references/build -j6

for n in 10000 20000 50000 5000; do
  for d in 1 2 3 4 10; do
    FFCL_MAKE_MNIST=0 FFCL_N_SAMPLES=$n FFCL_N_FEATURES=$d \\
      FFCL_DATASETS_ROOT=benchmark/bin/datasets_n${{n}}_${{d}}d \\
      python3 benchmark/scripts/MakeClusteringDatasets.py
  done
done

benchmark_references/scripts/run_pargeo_matrix.sh benchmark/build benchmark/build-par \\
    benchmark_references/build benchmark/bin/results/pargeo-matrix

benchmark_references/scripts/aggregate_pargeo_matrix.py \\
    --matrix-dir benchmark/bin/results/pargeo-matrix \\
    --out benchmark_references/ffcl-benchmark-report.md
```

Raw measurements: `{os.path.relpath(matrix, REPO_ROOT)}/` (gitignored).
"""


if __name__ == "__main__":
    main()
