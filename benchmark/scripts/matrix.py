"""The benchmark matrix and the cell keys it is made of.

One place defines which cells exist, so the runners, the C++ CLI and both table scripts agree. A cell
key is

    <library>__<algorithm>__k<k>__d<dim>__n<samples>__t<threads>__leaf<leaf>

`k` is 0 for the rows that do not depend on the mutual-reachability k, `leaf` is 0 for the algorithms
that do not build a tree.

This pass is a working overview: 10 000 samples, five feature counts, one and six threads, and only
the two best reference libraries per workload family. Every other adapter still builds and can be
measured one cell at a time with the per-cell CLI (see benchmark_references/README.md).
"""

import math
import os
import sys

SIZES = [10000]
DIMS = [1, 2, 3, 4, 10]
THREADS = [1, 6]
KS = [2, 5, 10]
# The two rows that are quadratic or worse in the sample count.
CAP_SAMPLES = 5000
CAP_ALGORITHMS = ("kmedoids", "mst_single")

REFERENCE_LEAF = 40

# The two best reference libraries per workload family, and only those, are measured in this pass.
SELECTED_REFERENCES = {
    "build": ["pico_tree", "arborx"],
    "knn": ["pico_tree", "arborx"],
    "radius": ["pico_tree", "arborx"],
    "dbscan": ["arborx", "pdbscan"],
    "mst": ["arborx", "pargeo"],
    "dendrogram": ["arborx", "pargeo"],
    "hdbscan": ["arborx", "pargeo"],
    "kmeans": ["mlpack", "sklearn"],
    "kmedoids": [],
    "condensed": [],
    "mst_single": [],
}

DATASETS = [
    "noisy_circles",
    "noisy_moons",
    "varied",
    "aniso",
    "blobs",
    "no_structure",
    "unbalanced_blobs",
]

# algorithm -> stages that carry the measurement, per library. The stage is what the C++ harness and
# the Python reference script emit; the table scripts group on (algorithm, stage).
FFCL_ALGORITHMS = {
    "build": ("kdtree", "tree_build"),
    "knn": ("kdtree", "knn"),
    "radius": ("kdtree", "radius"),
    "dbscan": ("dbscan", "full"),
    "mst": ("boruvka", "dual_tree"),
    "mst_single": ("boruvka", "single_tree"),
    "dendrogram": ("hdbscan", "dendrogram"),
    "condensed": ("hdbscan", "condensed"),
    "hdbscan": ("hdbscan", "full"),
    "kmeans": ("kmeans", "full"),
    "kmedoids": ("kmedoids", "full"),
}

# The rows that depend on the mutual-reachability k.
K_DEPENDENT = {"mst", "mst_single", "dendrogram", "condensed", "hdbscan"}

# The rows that build and use a KD-tree, so the leaf size is part of the key.
TREE_ALGORITHMS = set(FFCL_ALGORITHMS) - {"kmeans", "kmedoids"}

# library -> {algorithm: (algorithm, stage)} for every reference adapter that exists. The measured
# subset is SELECTED_REFERENCES; the rest are kept so a single cell can be run by hand.
REFERENCE_ALGORITHMS = {
    "nanoflann": {"build": ("kdtree", "tree_build"), "knn": ("kdtree", "knn")},
    "flann": {"build": ("kdtree", "tree_build"), "knn": ("kdtree", "knn")},
    "pico_tree": {
        "build": ("kdtree", "tree_build"),
        "knn": ("kdtree", "knn"),
        "radius": ("kdtree", "radius"),
    },
    "mlpack": {
        "build": ("kdtree", "tree_build"),
        "knn": ("kdtree", "knn"),
        "dbscan": ("dbscan", "full"),
        "mst": ("mst", "full"),
        "kmeans": ("kmeans", "full"),
    },
    "arborx": {
        "build": ("kdtree", "tree_build"),
        "knn": ("kdtree", "knn"),
        "radius": ("kdtree", "radius"),
        "dbscan": ("dbscan", "full"),
        "mst": ("mst", "full"),
        "dendrogram": ("dendrogram", "full"),
        "hdbscan": ("hdbscan", "dendrogram"),
    },
    "pdbscan": {"dbscan": ("dbscan", "full")},
    "pargeo": {
        "mst": ("mst", "full"),
        "dendrogram": ("dendrogram", "full"),
        "hdbscan": ("hdbscan", "dendrogram"),
    },
    "sklearn": {
        "build": ("kdtree", "tree_build"),
        "knn": ("kdtree", "knn"),
        "dbscan": ("dbscan", "full"),
        "kmeans": ("kmeans", "full"),
    },
    "scipy": {"build": ("kdtree", "tree_build"), "knn": ("kdtree", "knn")},
    "hdbscan": {"mst": ("hdbscan", "mst"), "hdbscan": ("hdbscan", "full")},
    "sklearn_extra": {"kmedoids": ("kmedoids", "full")},
}

# Rows where the library does produce a result for the same stage, but with a documented caveat.
# Shown with a dagger and excluded from the winner column.
PARTIAL = {
    ("mlpack", "mst"): "plain Euclidean MST, not mutual reachability",
}

# Rows where the library does not implement the stage at all: the cell measures a shorter pipeline, so
# printing a ratio would claim a result the library never computed. The cell is shown as a dash and the
# library is compared in the row it does complete instead (the dendrogram row).
INCOMPLETE = {
    ("arborx", "hdbscan"): "stops at the dendrogram, no flat labels",
    ("pargeo", "hdbscan"): "stops at the dendrogram, no flat labels",
}

# The reference libraries that scale with threads. The rest, and every Python row, are single
# threaded by construction and appear in the one-thread tables only.
PARALLEL_LIBRARIES = {"ffcl", "arborx", "pdbscan", "pargeo"}

SHORT = {
    "ffcl": "ffcl",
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

# Order the workload rows appear in the tables.
ROW_ORDER = [
    "build",
    "knn",
    "radius",
    "dbscan",
    "mst",
    "mst_single",
    "dendrogram",
    "condensed",
    "hdbscan",
    "kmeans",
    "kmedoids",
]


def leaf_for(n_samples):
    """FFCL's leaf size: sqrt(n)/3, floored at 16."""
    return max(16, int(math.sqrt(n_samples) / 3.0))


def cell_key(library, algorithm, k, dim, n, threads, leaf):
    return f"{library}__{algorithm}__k{k}__d{dim}__n{n}__t{threads}__leaf{leaf}"


def parse_key(key):
    library, algorithm, k, d, n, t, leaf = key.split("__")
    return {
        "library": library,
        "algorithm": algorithm,
        "k": int(k[1:]),
        "dim": int(d[1:]),
        "n": int(n[1:]),
        "threads": int(t[1:]),
        "leaf": int(leaf[4:]),
    }


def datasets_dir(n_samples, dim):
    return os.path.join("benchmark", "bin", f"datasets_n{n_samples}_{dim}d", "inputs")


def ffcl_cells():
    """Every FFCL cell of the matrix, as (key, dict) pairs."""
    cells = []
    for n in SIZES:
        for dim in DIMS:
            leaf = leaf_for(n)
            for threads in THREADS:
                for algorithm in FFCL_ALGORITHMS:
                    if algorithm in CAP_ALGORITHMS:
                        continue
                    if algorithm in K_DEPENDENT:
                        for k in KS:
                            key = cell_key("ffcl", algorithm, k, dim, n, threads, leaf)
                            cells.append((key, parse_key(key)))
                    else:
                        leaf_value = leaf if algorithm in TREE_ALGORITHMS else 0
                        key = cell_key("ffcl", algorithm, 0, dim, n, threads, leaf_value)
                        cells.append((key, parse_key(key)))
    for dim in DIMS:
        leaf = leaf_for(CAP_SAMPLES)
        for threads in THREADS:
            for algorithm, k in (("kmedoids", 0), ("mst_single", 2)):
                leaf_value = leaf if algorithm in TREE_ALGORITHMS else 0
                key = cell_key("ffcl", algorithm, k, dim, CAP_SAMPLES, threads, leaf_value)
                cells.append((key, parse_key(key)))
    return cells


def reference_cells():
    """Every measured reference cell, as (key, dict) pairs."""
    cells = []
    for n in SIZES:
        for dim in DIMS:
            for threads in THREADS:
                for algorithm, libraries in SELECTED_REFERENCES.items():
                    for library in libraries:
                        if threads == 6 and library not in PARALLEL_LIBRARIES:
                            continue
                        if library == "pargeo" and dim < 2:
                            continue
                        if library == "pdbscan" and dim < 2:
                            continue
                        if library == "arborx" and algorithm == "dbscan" and dim > 4:
                            continue
                        ks = KS if algorithm in K_DEPENDENT else [0]
                        for k in ks:
                            # pargeo's WSPD collapses at 10 features; k does not change the shape of
                            # the result there, so k = 2 carries that column.
                            if library == "pargeo" and dim >= 10 and algorithm in K_DEPENDENT and k != 2:
                                continue
                            leaf = REFERENCE_LEAF if algorithm in TREE_ALGORITHMS else 0
                            key = cell_key(library, algorithm, k, dim, n, threads, leaf)
                            cells.append((key, parse_key(key)))
    return cells


def python_reference_libraries():
    return {"sklearn", "scipy", "hdbscan", "sklearn_extra"}


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "ffcl"
    if which == "ffcl":
        for key, _ in ffcl_cells():
            print(key)
    else:
        for key, _ in reference_cells():
            print(key)
