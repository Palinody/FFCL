"""Reference measurements for the FFCL benchmark, one cell at a time.

    benchmark_reference.py --cell <library>__<algorithm>__k<k>__d<dim>__n<n>__t<threads>__leaf<leaf>

writes benchmark_references/bin/results/cells/<key>.json (or FFCL_RESULTS_DIR/cells/<key>.json),
overwriting only that file. The C++ adapters under benchmark_references/src write the same schema, so
the table scripts merge the two without knowing which language produced a row.

Reference libraries, and what each one stands in for:

    sklearn.neighbors.KDTree  general-purpose KD-tree, kNN
    scipy.spatial.cKDTree     the other widely used C KD-tree, kNN
    sklearn.cluster.DBSCAN    DBSCAN
    sklearn.cluster.KMeans    KMeans (Lloyd)
    hdbscan                   HDBSCAN*, the library FFCL's HDBSCAN is modelled on
    sklearn_extra.KMedoids    KMedoids (PAM)

FLANN, mlpack, pico_tree, ArborX, pdbscan and wangyiqiu are measured on the C++ side
(benchmark_references/src).

Run it with the interpreter that has the packages; the runners pass FFCL_PYTHON for that.
"""

import argparse
import importlib
import importlib.metadata
import json
import os
import statistics
import sys
import time
import warnings

import numpy as np

warnings.filterwarnings("ignore")

SCRIPTS_DIR = os.path.dirname(os.path.realpath(__file__))
REFERENCES_DIR = os.path.dirname(SCRIPTS_DIR)
REPO_ROOT = os.path.dirname(REFERENCES_DIR)
DATASETS_DIR = os.environ.get("FFCL_DATASETS_DIR")
RESULTS_DIR = os.environ.get("FFCL_RESULTS_DIR") or os.path.join(REFERENCES_DIR, "bin", "results")

# Must match benchmark/include/ffcl/benchmark/Params.hpp
N_QUERIES = 1000
K_NEAREST_NEIGHBORS = 2
MIN_CLUSTER_SIZE = 20
N_CENTROIDS = 8
N_MEDOIDS = 8
DBSCAN_RADIUS = 0.5
DBSCAN_MIN_SAMPLES = 5
TRIES = int(os.environ.get("FFCL_TRIES") or 3)

DATASET_NAMES = [
    "noisy_circles",
    "noisy_moons",
    "varied",
    "aniso",
    "blobs",
    "no_structure",
    "unbalanced_blobs",
]


def check_environment():
    """Fail before measuring if a reference package is missing."""
    required = [("numpy", "numpy"), ("sklearn", "scikit-learn"), ("scipy", "scipy"), ("hdbscan", "hdbscan")]
    missing = []
    for module, _ in required:
        try:
            importlib.import_module(module)
        except ImportError:
            missing.append(module)
    if missing:
        sys.exit(
            f"{sys.executable} is missing {', '.join(missing)}: install them or point FFCL_PYTHON at "
            "an interpreter that has them"
        )
    versions = ", ".join(f"{name} {importlib.metadata.version(name)}" for _, name in required)
    print(f"python {sys.version.split()[0]} ({sys.executable}), {versions}", file=sys.stderr)


def time_workload(workload, tries=TRIES):
    samples = []
    for _ in range(tries):
        start = time.perf_counter()
        workload()
        samples.append(time.perf_counter() - start)
    return statistics.fmean(samples), statistics.median(samples)


def record(out, library, algorithm, stage, dataset, n, leaf, threads, mean, median, note):
    out.write(
        json.dumps(
            {
                "library": library,
                "algorithm": algorithm,
                "stage": stage,
                "dataset": dataset,
                "n": n,
                "leaf": leaf,
                "threads": threads,
                "tries": TRIES,
                "mean": mean,
                "median": median,
                "note": note,
            }
        )
        + "\n"
    )


def load(datasets_dir, name):
    # ndmin=2: a one-feature dataset is a single column, and every estimator wants (n, d).
    return np.loadtxt(os.path.join(datasets_dir, name + ".txt"), dtype=np.float32, delimiter=" ", ndmin=2)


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


def run_sklearn(cell, datasets_dir, out):
    from sklearn.neighbors import KDTree

    for name in DATASET_NAMES:
        data = load(datasets_dir, name)
        n = len(data)
        queries = min(N_QUERIES, n)
        query_data = data[:queries]
        leaf = cell["leaf"]

        if cell["algorithm"] == "build":
            mean, median = time_workload(lambda: KDTree(data, leaf_size=leaf))
            record(out, "sklearn", "kdtree", "tree_build", name, n, leaf, 1, mean, median,
                   f"leaf={leaf}")
        elif cell["algorithm"] == "knn":
            tree = KDTree(data, leaf_size=leaf)
            mean, median = time_workload(
                lambda: tree.query(query_data, k=K_NEAREST_NEIGHBORS, dualtree=False, breadth_first=False)
            )
            record(out, "sklearn", "kdtree", "knn", name, n, leaf, 1, mean, median,
                   f"queries={queries} k={K_NEAREST_NEIGHBORS} strategy=single_tree")
        elif cell["algorithm"] == "dbscan":
            from sklearn.cluster import DBSCAN

            def run():
                return DBSCAN(eps=DBSCAN_RADIUS, min_samples=DBSCAN_MIN_SAMPLES).fit_predict(data)

            mean, median = time_workload(run)
            record(out, "sklearn", "dbscan", "full", name, n, 0, 1, mean, median,
                   f"radius={DBSCAN_RADIUS} min_samples={DBSCAN_MIN_SAMPLES}")
        elif cell["algorithm"] == "kmeans":
            from sklearn.cluster import KMeans

            def run():
                return KMeans(
                    n_clusters=N_CENTROIDS, init="k-means++", n_init=1, max_iter=100, algorithm="lloyd"
                ).fit_predict(data)

            mean, median = time_workload(run)
            record(out, "sklearn", "kmeans", "full", name, n, 0, 1, mean, median,
                   f"n_centroids={N_CENTROIDS} init=k-means++ n_init=1 algorithm=lloyd")
        else:
            raise SystemExit(f"sklearn: unsupported algorithm {cell['algorithm']}")


def run_scipy(cell, datasets_dir, out):
    from scipy.spatial import cKDTree

    for name in DATASET_NAMES:
        data = load(datasets_dir, name)
        n = len(data)
        queries = min(N_QUERIES, n)
        query_data = data[:queries]
        leaf = cell["leaf"]

        if cell["algorithm"] == "build":
            mean, median = time_workload(lambda: cKDTree(data, leafsize=leaf))
            record(out, "scipy", "kdtree", "tree_build", name, n, leaf, 1, mean, median, f"leaf={leaf}")
        elif cell["algorithm"] == "knn":
            tree = cKDTree(data, leafsize=leaf)
            mean, median = time_workload(
                lambda: tree.query(query_data, k=K_NEAREST_NEIGHBORS, workers=1)
            )
            record(out, "scipy", "kdtree", "knn", name, n, leaf, 1, mean, median,
                   f"queries={queries} k={K_NEAREST_NEIGHBORS}")
        else:
            raise SystemExit(f"scipy: unsupported algorithm {cell['algorithm']}")


def run_hdbscan(cell, datasets_dir, out):
    import hdbscan
    from hdbscan._hdbscan_boruvka import KDTreeBoruvkaAlgorithm
    from sklearn.neighbors import KDTree

    k = cell["k"]
    min_samples = k - 1
    leaf = cell["leaf"]

    for name in DATASET_NAMES:
        data = load(datasets_dir, name)
        n = len(data)
        tree = KDTree(data, leaf_size=leaf)

        if cell["algorithm"] == "mst":
            # hdbscan computes the core distances in the Boruvka object's constructor, so
            # construction and spanning_tree() are timed together to match FFCL's make_tree_2.
            def run_mst():
                algorithm = KDTreeBoruvkaAlgorithm(
                    tree,
                    min_samples,
                    metric="euclidean",
                    leaf_size=leaf,
                    approx_min_span_tree=False,
                    n_jobs=1,
                )
                return algorithm.spanning_tree()

            mean, median = time_workload(run_mst)
            record(out, "hdbscan", "hdbscan", "mst", name, n, leaf, 1, mean, median,
                   f"k_nearest_neighbors={k} approx=False")
        elif cell["algorithm"] == "hdbscan":
            def run_full():
                return hdbscan.HDBSCAN(
                    min_cluster_size=MIN_CLUSTER_SIZE,
                    min_samples=min_samples,
                    core_dist_n_jobs=1,
                    allow_single_cluster=True,
                    algorithm="boruvka_kdtree",
                    approx_min_span_tree=False,
                    leaf_size=leaf,
                ).fit_predict(data)

            mean, median = time_workload(run_full)
            record(out, "hdbscan", "hdbscan", "full", name, n, leaf, 1, mean, median,
                   f"k_nearest_neighbors={k} min_cluster_size={MIN_CLUSTER_SIZE}")
        else:
            raise SystemExit(f"hdbscan: unsupported algorithm {cell['algorithm']}")


def run_sklearn_extra(cell, datasets_dir, out):
    from sklearn_extra.cluster import KMedoids

    for name in DATASET_NAMES:
        data = load(datasets_dir, name)
        n = len(data)

        def run():
            return KMedoids(n_clusters=N_MEDOIDS, method="pam", init="k-medoids++", max_iter=100).fit_predict(data)

        mean, median = time_workload(run)
        record(out, "sklearn_extra", "kmedoids", "full", name, n, 0, 1, mean, median,
               f"n_medoids={N_MEDOIDS} method=pam")


RUNNERS = {"sklearn": run_sklearn, "scipy": run_scipy, "hdbscan": run_hdbscan,
           "sklearn_extra": run_sklearn_extra}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cell", required=True, help="library__algorithm__k<k>__d<dim>__n<n>__t<threads>__leaf<leaf>")
    parser.add_argument("--datasets", default=None, help="dataset directory (default: derived from the key)")
    parser.add_argument("--cells-dir", default=None, help="cell output directory")
    args = parser.parse_args()

    check_environment()
    cell = parse_key(args.cell)
    runner = RUNNERS.get(cell["library"])
    if runner is None:
        raise SystemExit(f"unknown python reference library {cell['library']}")

    datasets_dir = args.datasets or DATASETS_DIR or os.path.join(
        REPO_ROOT, "benchmark", "bin", f"datasets_n{cell['n']}_{cell['dim']}d", "inputs"
    )
    cells_dir = args.cells_dir or os.path.join(RESULTS_DIR, "cells")
    os.makedirs(cells_dir, exist_ok=True)

    path = os.path.join(cells_dir, args.cell + ".json")
    with open(path, "w") as out:
        runner(cell, datasets_dir, out)
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
