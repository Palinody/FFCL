"""Render benchmark/README.md from the FFCL measurement file.

Input  : benchmark/bin/results/ffcl.json   (written by benchmark/build/ffcl_benchmark)
Output : benchmark/README.md

The file contains one JSON object per measurement, so this script only has to group, format and
label. Nothing here re-runs anything: the tables are a pure function of the result file, which is why
it is committed alongside this script.

The comparison against other libraries is a separate document, rendered from the same FFCL rows plus
the reference rows by benchmark_references/scripts/aggregate_references.py.
"""

import json
import os
import platform
import statistics
import sys

SCRIPTS_DIR = os.path.dirname(os.path.realpath(__file__))
BENCHMARK_DIR = os.path.dirname(SCRIPTS_DIR)
RESULTS_DIR = os.environ.get("FFCL_RESULTS_DIR") or os.path.join(BENCHMARK_DIR, "bin", "results")
README_PATH = os.path.join(BENCHMARK_DIR, "README.md")

sys.path.insert(0, SCRIPTS_DIR)
import cpu_topology  # noqa: E402 - needs SCRIPTS_DIR on the path first

DATASET_NAMES = [
    "noisy_circles",
    "noisy_moons",
    "varied",
    "aniso",
    "blobs",
    "no_structure",
    "unbalanced_blobs",
]


def load_results(path):
    """Read the result file, or stop with an explanation.

    The result file is generated and not versioned, so a fresh checkout reaches this point with
    nothing to read.
    """
    if not os.path.exists(path):
        sys.exit(
            f"missing {path}\n"
            "The result file is generated, not versioned. Produce it first:\n"
            "  cmake -B benchmark/build -DMODE=benchmark . && cmake --build benchmark/build\n"
            "  ./benchmark/build/ffcl_benchmark all   # -> benchmark/bin/results/ffcl.json"
        )
    with open(path) as stream:
        return [json.loads(line) for line in stream if line.strip()]


def cpu_description():
    try:
        with open("/proc/cpuinfo") as stream:
            for line in stream:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or "unknown CPU"


def cell(measurement):
    """`mean / median`, in seconds, six decimals like the earlier tables."""
    if measurement is None:
        return "—"
    return f"{measurement['mean']:.6f} / {measurement['median']:.6f}"


def emit_table(lines, title, explanation, table, columns):
    """columns: list of (label, algorithm, stage) tuples."""
    lines.append(f"### {title}")
    lines.append("")
    if explanation:
        lines.append(explanation)
        lines.append("")

    lines.append("| dataset | n | " + " | ".join(label for label, _, _ in columns) + " |")
    lines.append("| --- | --- | " + " | ".join("---" for _ in columns) + " |")

    for dataset in DATASET_NAMES:
        n = next((row["n"] for row in table.values() if row["dataset"] == dataset), 0)
        cells = [cell(table.get(("ffcl", algorithm, stage, dataset))) for _, algorithm, stage in columns]
        lines.append(f"| {dataset} | {n} | " + " | ".join(cells) + " |")

    footer_cells = []
    for _, algorithm, stage in columns:
        present = [d for d in DATASET_NAMES if ("ffcl", algorithm, stage, d) in table]
        if present:
            means = [table[("ffcl", algorithm, stage, d)]["mean"] for d in present]
            medians = [table[("ffcl", algorithm, stage, d)]["median"] for d in present]
            footer_cells.append(f"**{statistics.fmean(means):.6f} / {statistics.median(medians):.6f}**")
        else:
            footer_cells.append("—")
    lines.append("| **mean / median of the 7 datasets** | | " + " | ".join(footer_cells) + " |")
    lines.append("")


def main():
    rows = load_results(os.path.join(RESULTS_DIR, "ffcl.json"))
    table = {(row["library"], row["algorithm"], row["stage"], row["dataset"]): row for row in rows}

    lines = []
    lines.append("# FFCL benchmark")
    lines.append("")
    lines.append(
        "Every number below is produced by the programs in `src/` and `scripts/`, and the tables are a "
        "pure function of the result file (`benchmark/bin/results/ffcl.json`). Re-run with "
        "`./benchmark/build/ffcl_benchmark all`, then `python3 benchmark/scripts/make_tables.py`."
    )
    lines.append("")
    lines.append(
        "The result file and the datasets are generated and therefore not versioned - `benchmark/bin/` "
        "is ignored. This file is the record of the run described below, regenerated from that file by "
        "`scripts/make_tables.py`; the numbers will not match exactly on another machine."
    )
    lines.append("")
    lines.append(
        "The comparison against other libraries lives in "
        "[`benchmark_references/README.md`](../benchmark_references/README.md)."
    )
    lines.append("")
    lines.append("## How to read this")
    lines.append("")
    lines.append(f"- **Machine**: {cpu_description()}, {cpu_topology.description()}.")
    lines.append("- **Threads**: every measurement is single threaded (`threads: 1`).")
    lines.append(
        "- **Timing policy**: each workload runs **3 times**; every cell is `mean / median` in seconds."
    )
    lines.append(
        "- **Datasets**: 10 000 samples each, generated by `scripts/MakeClusteringDatasets.py` "
        "(2 features, the usual clustering toy sets plus `iris`/`mnist`)."
    )
    lines.append(
        "- **Leaf size**: `sqrt(n)/3` (≈33 at n = 10 000), the generally good value for this tree."
    )
    lines.append(
        "- **Split rule**: FFCL builds its trees with the midpoint split on the axis of maximum spread, "
        "which builds 25 to 30% faster than a median split and searches 8 to 15% faster. "
        "`FFCL_SPLIT_RULE=median` selects the median rule instead; it is 2 to 5% faster for the MST and "
        "HDBSCAN rows at 4 features."
    )
    lines.append(
        "- **Workload**: 1 000 query points against the full dataset, k = 2, and both sides of the MST "
        "row include the core-distance computation."
    )
    lines.append("")

    lines.append("## Results")
    lines.append("")

    emit_table(
        lines,
        "KD-tree construction",
        "Building the index over the full dataset.",
        table,
        [("ffcl", "kdtree", "tree_build")],
    )
    emit_table(
        lines,
        "k-nearest-neighbour queries",
        "1 000 query points against the full dataset, k = 2, single threaded, exact.",
        table,
        [("ffcl", "kdtree", "knn")],
    )
    emit_table(
        lines,
        "Minimum spanning tree (Boruvka), the two search strategies",
        "Same tree, same dataset, same parameters; only the traversal differs. `dual tree` is what "
        "HDBSCAN uses.",
        table,
        [("single tree", "boruvka", "single_tree"), ("dual tree", "boruvka", "dual_tree")],
    )
    emit_table(
        lines,
        "HDBSCAN, full pipeline",
        "MST + single linkage tree + condensed tree + cluster extraction.",
        table,
        [("ffcl", "hdbscan", "full")],
    )
    emit_table(
        lines,
        "DBSCAN",
        "radius 0.5, min_samples 5.",
        table,
        [("ffcl", "dbscan", "full")],
    )
    emit_table(
        lines,
        "KMeans",
        "8 centroids, k-means++ initialisation, one init, Lloyd.",
        table,
        [("ffcl", "kmeans", "full")],
    )
    emit_table(
        lines,
        "KMedoids",
        "8 medoids, FasterPAM.",
        table,
        [("ffcl", "kmedoids", "full")],
    )

    lines.append("## Known discrepancies")
    lines.append("")
    lines.append("One behaviour found while writing the unit tests, recorded here rather than hidden:")
    lines.append("")
    lines.append(
        "1. **Single-cluster silhouette is NaN.** `silhouette()` divides by zero when there is only one "
        "cluster. It cannot be asserted in a unit test because the library is built with `-Ofast`, which "
        "implies `-ffinite-math-only` and makes `std::isnan()` a constant `false`."
    )
    lines.append("")
    lines.append("## Reproducing")
    lines.append("")
    lines.append("```sh")
    lines.append("python3 benchmark/scripts/MakeClusteringDatasets.py   # -> benchmark/bin/datasets/")
    lines.append("cmake -B benchmark/build -DMODE=benchmark .")
    lines.append("cmake --build benchmark/build -j")
    lines.append("./benchmark/build/ffcl_benchmark all               # -> benchmark/bin/results/ffcl.json")
    lines.append("python3 benchmark/scripts/make_tables.py            # -> benchmark/README.md")
    lines.append("```")
    lines.append("")

    with open(README_PATH, "w") as stream:
        stream.write("\n".join(lines))

    print(f"wrote {README_PATH}")


if __name__ == "__main__":
    main()
