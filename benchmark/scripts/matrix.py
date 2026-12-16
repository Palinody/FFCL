"""The benchmark matrix and the cell keys it is made of.

One place defines which cells exist, so the runners, the C++ CLI and both table scripts agree. A cell
key is

    <library>__<algorithm>__k<k>__d<dim>__n<samples>__t<threads>__leaf<leaf>

`k` is 0 for the rows that do not depend on the mutual-reachability k, `leaf` is 0 for the algorithms
that do not build a tree.

This pass is a working overview: 10 000 samples, five feature counts, one and six threads, and the
reference libraries in SELECTED_REFERENCES (the two best per workload family, plus `clustering` and
`eleobert`). Every other adapter still builds and can be measured one cell at a time with the per-cell
CLI (see benchmark_references/README.md).
"""

import math
import os
import sys



def _from_environment(name, default):
    """A comma separated list from the environment, or the default.

    The full matrix above is measured on a quiet six-core desktop. A shared four-vCPU CI runner cannot
    afford it, so the workflow narrows the matrix through these variables instead of keeping a second
    copy of the cell list. The defaults are the published tables, unchanged.
    """
    value = os.environ.get(name)
    if not value:
        return default
    return [int(field) for field in value.split(",") if field.strip()]


SIZES = _from_environment("FFCL_MATRIX_SIZES", [10000])
DIMS = _from_environment("FFCL_MATRIX_DIMS", [1, 2, 3, 4, 10])
THREADS = _from_environment("FFCL_MATRIX_THREADS", [1, 6])
KS = _from_environment("FFCL_MATRIX_KS", [2, 5, 10])
# The two rows that are quadratic or worse in the sample count.
CAP_SAMPLES = int(os.environ.get("FFCL_MATRIX_CAP_SAMPLES") or 5000)
CAP_ALGORITHMS = ("kmedoids", "mst_single")

REFERENCE_LEAF = 40

# The reference libraries measured in this pass. The two best per family stay first (pico_tree and
# ArborX for build/kNN/radius, ArborX and pdbscan for DBSCAN, ArborX and wangyiqiu for MST/dendrogram,
# mlpack and sklearn for KMeans); `clustering` is the modern alternative that covers DBSCAN, the whole
# HDBSCAN family and KMeans, and `eleobert` is the high-speed sequential DBSCAN for 2-D and 3-D.
#
# `wangyiqiu` is the parallel HDBSCAN of Wang, Yu, Gu and Shun, "Fast Parallel Algorithms for Euclidean
# Minimum Spanning Tree and Hierarchical Spatial Clustering" - pargeo's `hdbscan`, cloned from
# github.com/wangyiqiu/hdbscan. It was previously labelled `pargeo` after the paper's implementation
# name, which nobody recognised; the column now carries the repository owner and the report keeps the
# provenance in a footnote.
SELECTED_REFERENCES = {
    "build": ["pico_tree", "arborx"],
    "knn": ["pico_tree", "arborx"],
    "radius": ["pico_tree", "arborx"],
    "dbscan": ["arborx", "pdbscan", "eleobert", "clustering"],
    "mst": ["arborx", "wangyiqiu", "clustering"],
    "dendrogram": ["arborx", "wangyiqiu", "clustering"],
    "hdbscan": ["clustering"],
    "condensed": ["clustering"],
    "kmeans": ["mlpack", "sklearn", "clustering"],
    "kmedoids": [],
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

# The reference libraries in the order the report's columns use, so that a selection is printed and
# rendered in a stable order. `matrix.py libraries` prints the subset a CI run keeps.
SELECTED_REFERENCES_ORDER = [
    "pico_tree",
    "arborx",
    "pdbscan",
    "wangyiqiu",
    "mlpack",
    "sklearn",
    "clustering",
    "eleobert",
    "nanoflann",
    "flann",
    "scipy",
    "hdbscan",
    "sklearn_extra",
]

# The label a CI run names a library by, and the id the cell keys use. Only pico differs: the label
# is short because it is a `bench:pico` GitHub label, the id is the repository's name.
CI_LIBRARY_LABELS = {
    "pico": "pico_tree",
    "arborx": "arborx",
    "pdbscan": "pdbscan",
    "wangyiqiu": "wangyiqiu",
    "mlpack": "mlpack",
    "sklearn": "sklearn",
    "clustering": "clustering",
    "eleobert": "eleobert",
    "nanoflann": "nanoflann",
    "flann": "flann",
}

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
    "wangyiqiu": {
        "mst": ("mst", "full"),
        "dendrogram": ("dendrogram", "full"),
        "hdbscan": ("hdbscan", "dendrogram"),
    },
    # Lallapallooza/clustering: the only reference that completes the whole HDBSCAN family, so it
    # carries the condensed and full-HDBSCAN rows as well as the tree stages.
    "clustering": {
        "dbscan": ("dbscan", "full"),
        "mst": ("mst", "full"),
        "dendrogram": ("dendrogram", "full"),
        "condensed": ("condensed", "full"),
        "hdbscan": ("hdbscan", "full"),
        "kmeans": ("kmeans", "full"),
    },
    # Eleobert/dbscan: sequential, float, 2-D and 3-D point clouds only.
    "eleobert": {"dbscan": ("dbscan", "full")},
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
    ("clustering", "hdbscan"): "no allow_single_cluster, so it splits where FFCL collapses to one cluster",
}

# Rows where the library does not implement the stage at all: the cell measures a shorter pipeline, so
# printing a ratio would claim a result the library never computed. The cell is shown as a dash and the
# library is compared in the row it does complete instead (the dendrogram row).
INCOMPLETE = {
    ("arborx", "hdbscan"): "stops at the dendrogram, no flat labels",
    ("wangyiqiu", "hdbscan"): "stops at the dendrogram, no flat labels",
}

# Cells that are dashes on purpose, with the reason. Rendered as the "Cells that are empty on
# purpose" table in benchmark_references/README.md.
EMPTY_CELLS = [
    ("wangyiqiu", "1-D; 10-D at k = 5 and k = 10", "instantiates `hdbscan<dim>()` for dim 2 to 20; its WSPD collapses at 10 features, so only k = 2 is measured there"),
    ("pdbscan", "1-D", "the grid needs two features"),
    ("arborx", "dbscan at 10-D", "the DBSCAN backend is grid based and refuses more than a handful of dimensions"),
    ("arborx", "hdbscan (every cell)", "stops at the dendrogram, no flat labels"),
    ("wangyiqiu", "hdbscan (every cell)", "stops at the dendrogram, no flat labels"),
    ("eleobert", "1-D, 4-D, 10-D", "`point2`/`point3` point types, 2-D and 3-D only"),
    ("eleobert", "6 threads", "sequential, no thread knob"),
    ("pico_tree", "6 threads", "single-threaded by construction"),
    ("mlpack", "6 threads", "single-threaded by construction"),
    ("sklearn", "6 threads", "single-threaded by construction"),
    ("clustering", "none", "covers every measured dimension and stage, at one and six threads"),
]

# The reference libraries that scale with threads. The rest, and every Python row, are single
# threaded by construction and appear in the one-thread tables only.
PARALLEL_LIBRARIES = {"ffcl", "arborx", "pdbscan", "wangyiqiu", "clustering"}

SHORT = {
    "ffcl": "ffcl",
    "nanoflann": "nano",
    "flann": "flann",
    "pico_tree": "pico",
    "mlpack": "mlpack",
    "arborx": "arborx",
    "pdbscan": "pdbscan",
    "wangyiqiu": "wangyiqiu",
    "sklearn": "sklearn",
    "scipy": "scipy",
    "hdbscan": "hdbscan",
    "sklearn_extra": "sk-medoids",
    "clustering": "clustering",
    "eleobert": "eleobert",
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


def selected_libraries():
    """The reference libraries to measure.

    Empty means every library SELECTED_REFERENCES names. FFCL_MATRIX_LIBRARIES narrows it, which is
    how the CI job builds only the libraries a pull request can plausibly have moved. Both the short
    label (`pico`) and the cell-key id (`pico_tree`) are accepted.
    """
    value = os.environ.get("FFCL_MATRIX_LIBRARIES")
    if not value:
        return None
    names = {field.strip() for field in value.split(",") if field.strip()}
    return {CI_LIBRARY_LABELS.get(name, name) for name in names}


def ffcl_partner(ref_cell):
    """The FFCL cell a reference cell is compared against.

    Same algorithm, k, dimension, sample count and thread count; the library is `ffcl` and the leaf
    size is FFCL's own, because the two sides are different tree implementations and each keeps its
    default.
    """
    algorithm = ref_cell["algorithm"]
    leaf = leaf_for(ref_cell["n"]) if algorithm in TREE_ALGORITHMS else 0
    return cell_key("ffcl", algorithm, ref_cell["k"], ref_cell["dim"], ref_cell["n"], ref_cell["threads"], leaf)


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
    only = selected_libraries()
    cells = []
    for n in SIZES:
        for dim in DIMS:
            for threads in THREADS:
                for algorithm, libraries in SELECTED_REFERENCES.items():
                    for library in libraries:
                        if only is not None and library not in only:
                            continue
                        if threads > 1 and library not in PARALLEL_LIBRARIES:
                            continue
                        if library == "wangyiqiu" and dim < 2:
                            continue
                        if library == "pdbscan" and dim < 2:
                            continue
                        # Eleobert's point types are 2-D and 3-D only.
                        if library == "eleobert" and dim not in (2, 3):
                            continue
                        if library == "arborx" and algorithm == "dbscan" and dim > 4:
                            continue
                        ks = KS if algorithm in K_DEPENDENT else [0]
                        for k in ks:
                            # wangyiqiu's WSPD collapses at 10 features; k does not change the shape of
                            # the result there, so k = 2 carries that column.
                            if library == "wangyiqiu" and dim >= 10 and algorithm in K_DEPENDENT and k != 2:
                                continue
                            leaf = REFERENCE_LEAF if algorithm in TREE_ALGORITHMS else 0
                            key = cell_key(library, algorithm, k, dim, n, threads, leaf)
                            cells.append((key, parse_key(key)))
    return cells


def python_reference_libraries():
    return {"sklearn", "scipy", "hdbscan", "sklearn_extra"}


def ffcl_pairs():
    """(a_key, b_key) pairs for the FFCL-only comparison: the same cell on both sides."""
    return [(key, key) for key, _ in ffcl_cells()]


def reference_pairs():
    """(ffcl_key, reference_key) pairs for the reference comparison.

    The FFCL partner is measured in the same session, so the ratio is a same-job ratio and does not
    depend on the host CPU.
    """
    return [(ffcl_partner(cell), key) for key, cell in reference_cells()]


def _print_pairs(pairs):
    for a_key, b_key in pairs:
        print(a_key, b_key)


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "ffcl"
    if which == "ffcl":
        for key, _ in ffcl_cells():
            print(key)
    elif which == "refs":
        for key, _ in reference_cells():
            print(key)
    elif which == "pairs-ffcl":
        _print_pairs(ffcl_pairs())
    elif which == "pairs-refs":
        _print_pairs(reference_pairs())
    elif which == "libraries":
        # The libraries reference_cells() actually keeps, as the labels the workflow passes to
        # install_references.sh --only.
        libraries = {cell["library"] for _, cell in reference_cells()}
        for label, library in CI_LIBRARY_LABELS.items():
            if library in libraries:
                print(label)
    else:
        raise SystemExit(f"unknown matrix '{which}': use ffcl, refs, pairs-ffcl, pairs-refs or libraries")
