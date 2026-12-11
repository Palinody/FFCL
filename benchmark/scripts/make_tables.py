"""Render benchmark/README.md or a machine snapshot report from FFCL cell files.

Input  : benchmark/bin/results/cells/<key>.json   (one file per cell, written by ffcl_benchmark)
         or --from-snapshot <path>.json           (a committed machine snapshot)
Output : benchmark/README.md (default on Linux)
         benchmark/local_results.md (default outside Linux unless --output is given)

A cell file holds one JSON measurement per dataset. A table cell is the geometric mean of those
per-dataset means, in milliseconds. Nothing here re-runs anything: the tables are a pure function of
the cell files, so any single cell can be recomputed on its own and the whole table rebuilt cheaply.

The cross-library ratio tables live in benchmark_references/README.md.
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
BENCHMARK_DIR = os.path.dirname(SCRIPTS_DIR)
REPO_ROOT = os.path.dirname(BENCHMARK_DIR)
CELLS_DIR = os.environ.get("FFCL_CELLS_DIR") or os.path.join(BENCHMARK_DIR, "bin", "results", "cells")
README_PATH = os.path.join(BENCHMARK_DIR, "README.md")
M3_REPORT_PATH = os.path.join(BENCHMARK_DIR, "apple_m3_pro_macos.md")

sys.path.insert(0, SCRIPTS_DIR)
import cpu_topology  # noqa: E402 - needs SCRIPTS_DIR on the path first
import matrix  # noqa: E402


def load_cells(cells_dir):
    """(algorithm, k, dim, n, threads) -> geometric mean in ms, from the cell files."""
    cells = {}
    for path in glob.glob(os.path.join(cells_dir, "ffcl__*.json")):
        cell = matrix.parse_key(os.path.basename(path)[:-5])
        _, stage = matrix.FFCL_ALGORITHMS[cell["algorithm"]]
        rows = [json.loads(line) for line in open(path) if line.strip()]
        rows = [r for r in rows if r["stage"] == stage]
        if len(rows) != len(matrix.DATASETS):
            continue
        key = (cell["algorithm"], cell["k"], cell["dim"], cell["n"], cell["threads"])
        cells[key] = math.exp(sum(math.log(r["mean"]) for r in rows) / len(rows)) * 1000.0
    return cells


def load_snapshot(path):
    """Load a committed snapshot JSON and return (cells_dict, metadata_dict)."""
    with open(path) as stream:
        data = json.load(stream)
    cells = {}
    for raw_key, ms in data["cells_ms"].items():
        cell = matrix.parse_key(raw_key)
        key = (cell["algorithm"], cell["k"], cell["dim"], cell["n"], cell["threads"])
        cells[key] = float(ms)
    return cells, data


def save_snapshot(path, cells):
    """Dump the current cell timings and live host metadata as a snapshot JSON."""
    payload = {
        "title": f"FFCL benchmark on {cpu_description()}",
        "machine": f"{cpu_description()}, {cpu_topology.description()}",
        "os": f"{platform.system()} {platform.release()} ({platform.machine()})",
        "arch": platform.machine(),
        "cells_ms": {
            matrix.cell_key(
                "ffcl",
                alg,
                k,
                dim,
                n,
                threads,
                matrix.leaf_for(n) if alg in matrix.TREE_ALGORITHMS else 0,
            ): round(ms, 6)
            for (alg, k, dim, n, threads), ms in sorted(cells.items())
        },
        "notes": [],
    }
    os.makedirs(os.path.dirname(os.path.realpath(path)), exist_ok=True)
    with open(path, "w") as stream:
        json.dump(payload, stream, indent=2)
        stream.write("\n")


def cpu_description():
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


def fmt(value):
    if value is None:
        return "—"
    if value >= 100:
        return f"{value:.0f}"
    if value >= 10:
        return f"{value:.1f}"
    return f"{value:.6f}" if value < 1 else f"{value:.2f}"


def row_label(algorithm, k):
    return f"{algorithm} k={k}" if k else algorithm


def table(cells, dim, threads, n_values, algorithms):
    lines = ["| workload | " + " | ".join(f"n = {n}" for n in n_values) + " |",
             "|" + "---|" * (len(n_values) + 1)]
    for algorithm in algorithms:
        ks = matrix.KS if algorithm in matrix.K_DEPENDENT else [0]
        for k in ks:
            cells_text = []
            for n in n_values:
                cells_text.append(fmt(cells.get((algorithm, k, dim, n, threads))))
            lines.append(f"| {row_label(algorithm, k)} | " + " | ".join(cells_text) + " |")
    return "\n".join(lines)


def render_snapshot_report(cells, meta, snapshot_path, output_path):
    """Render a standalone machine snapshot report using dynamic metadata from the JSON."""
    rel_snap = os.path.relpath(os.path.realpath(snapshot_path), REPO_ROOT).replace(os.sep, "/")
    rel_out = os.path.relpath(os.path.realpath(output_path), REPO_ROOT).replace(os.sep, "/")
    ref_report = meta.get("reference_report", "../benchmark_references/README.md")

    lines = []
    lines.append(f"# {meta.get('title', 'FFCL benchmark')}")
    lines.append("")
    lines.append(
        "FFCL alone, in milliseconds. Every number in this report is rendered from the committed "
        f"snapshot [`{rel_snap}`]({os.path.relpath(os.path.realpath(snapshot_path), os.path.dirname(os.path.realpath(output_path))).replace(os.sep, '/')}) "
        "by `benchmark/scripts/make_tables.py`. The Linux `x86_64` baseline lives in "
        "[`benchmark/README.md`](README.md), and the matching reference comparison lives in "
        f"[`{ref_report.replace('../', '')}`]({ref_report})."
    )
    lines.append("")
    lines.append("## How to read this")
    lines.append("")
    if meta.get("machine"):
        lines.append(f"* **Machine**: {meta['machine']}.")
    if meta.get("os"):
        lines.append(f"* **OS**: {meta['os']}.")
    if meta.get("compiler"):
        lines.append(f"* **Compiler**: {meta['compiler']}.")
    if meta.get("flags"):
        lines.append(f"* **Flags**: {meta['flags']}.")
    if meta.get("commit") or meta.get("date"):
        parts = []
        if meta.get("commit"):
            parts.append(f"base commit `{meta['commit']}`")
        if meta.get("date"):
            parts.append(meta["date"])
        lines.append(f"* **Snapshot**: {', '.join(parts)}.")
    lines.append(
        "* **Timing**: each workload runs 3 times per dataset; a table cell is the geometric mean over "
        "the 7 datasets of the per dataset mean, in **ms**. Only the mean is shown. A multi thread cell "
        "is the best of 3 whole runs, ranked by median."
    )
    lines.append(
        "* **Datasets**: the 7 generated sets of `MakeClusteringDatasets.py`, 10 000 samples each, at "
        "1, 2, 3, 4, and 10 features. `kmedoids` and the single tree MST are capped at 5 000 samples."
    )
    lines.append(
        "* **Leaf size**: `max(16, sqrt(n)/3)`, equal to 33 at 10 000 samples and 23 at the 5 000 sample cap."
    )
    lines.append("")

    notes = meta.get("notes") or []
    if notes:
        lines.append("## Notes")
        lines.append("")
        for note in notes:
            lines.append(f"* {note}")
        lines.append("")

    main_algorithms = [a for a in matrix.ROW_ORDER if a not in matrix.CAP_ALGORITHMS]
    for dim in matrix.DIMS:
        lines.append(f"## {dim}D")
        lines.append("")
        for threads in matrix.THREADS:
            lines.append(f"### {threads} thread{'s' if threads > 1 else ''}")
            lines.append("")
            lines.append(table(cells, dim, threads, matrix.SIZES, main_algorithms))
            lines.append("")

    lines.append("## Capped rows, 5 000 samples")
    lines.append("")
    lines.append(
        "The single tree MST is quadratic in the sample count and KMedoids builds a full distance "
        "matrix, so both are measured at 5 000 samples only. The single tree MST is at k = 2."
    )
    lines.append("")
    for threads in matrix.THREADS:
        lines.append(f"### {threads} thread{'s' if threads > 1 else ''}")
        lines.append("")
        lines.append("| dim | mst_single k=2 | kmedoids |")
        lines.append("|---|---|---|")
        for dim in matrix.DIMS:
            single = cells.get(("mst_single", 2, dim, matrix.CAP_SAMPLES, threads))
            medoids = cells.get(("kmedoids", 0, dim, matrix.CAP_SAMPLES, threads))
            lines.append(f"| {dim} | {fmt(single)} | {fmt(medoids)} |")
        lines.append("")

    lines.append("## Reproducing")
    lines.append("")
    lines.append("```sh")
    lines.append(f"python3 benchmark/scripts/make_tables.py --from-snapshot {rel_snap} --output {rel_out}")
    lines.append("```")
    lines.append("")
    return "\n".join(lines)


def render_live_report(cells, output_path):
    """Render the live cell store report (preserving upstream Linux benchmark/README.md format)."""
    lines = []
    lines.append("# FFCL benchmark")
    lines.append("")
    lines.append(
        "FFCL alone, in milliseconds. Every number is a pure function of the cell files under "
        "`benchmark/bin/results/cells/`, one file per table cell; `benchmark/scripts/make_tables.py` "
        "renders this document from them. The cross-library comparison lives in "
        "[`benchmark_references/README.md`](../benchmark_references/README.md)."
    )
    if os.path.realpath(output_path) == os.path.realpath(README_PATH) and os.path.exists(M3_REPORT_PATH):
        lines.append("")
        lines.append(
            "For Apple Silicon results (190 cells on Apple M3 Pro, macOS arm64), see "
            "[`benchmark/apple_m3_pro_macos.md`](apple_m3_pro_macos.md)."
        )
    lines.append("")
    lines.append("## How to read this")
    lines.append("")
    lines.append(f"- **Machine**: {cpu_description()}, {cpu_topology.description()}, governor `performance`.")
    lines.append(
        "- **Timing**: each workload runs 3 times per dataset; a table cell is the geometric mean over "
        "the 7 datasets of the per-dataset mean, in **ms**. Only the mean is shown. A multi-thread cell "
        "is the best of 3 whole runs, ranked by median."
    )
    lines.append(
        "- **Datasets**: the 7 generated sets of `MakeClusteringDatasets.py`, 10 000 samples each, at "
        "1, 2, 3, 4 and 10 features. `kmedoids` and the single-tree MST are capped at 5 000 samples."
    )
    lines.append(
        "- **Leaf size**: `max(16, sqrt(n)/3)` — 33 at 10 000 samples and 23 at the 5 000-sample cap."
    )
    lines.append(
        "- **Threads**: 1 and 6, pinned with `taskset` to one hardware thread per physical core, "
        "`OMP_NUM_THREADS=N OMP_PROC_BIND=true OMP_PLACES=cores`."
    )
    lines.append(
        "- **Snapshot, not a build artefact.** These tables describe one run on one machine. The cell "
        "files under `benchmark/bin/results/cells/` are gitignored, so a fresh clone cannot regenerate "
        "them without re-running the cells. Any single cell can be recomputed with the per-cell "
        "command below and the whole document regenerated from the cell store."
    )
    lines.append("")
    lines.append("## What each row times")
    lines.append("")
    lines.append(
        "Every row is cumulative: it is timed **from the raw dataset to the algorithm's result**, not "
        "from an intermediate stage. The two exceptions are the query rows, which measure operations "
        "on an already-built tree and therefore exclude the build."
    )
    lines.append("")
    lines.append("| row | what the timed region includes |")
    lines.append("|---|---|")
    lines.append("| `build` | KD-tree construction |")
    lines.append("| `knn`, `radius` | query only, 1 000 queries against a pre-built tree (the stated exception) |")
    lines.append("| `dbscan` | index build + clustering |")
    lines.append("| `mst k` | index build + core distances + Borůvka (dual tree) |")
    lines.append("| `mst_single k` | index build + core distances + Borůvka (single tree) |")
    lines.append("| `dendrogram k` | build + core distances + Borůvka + single-linkage tree |")
    lines.append("| `condensed k` | all of the above + condensed tree |")
    lines.append("| `hdbscan k` | all of the above + flat cluster extraction |")
    lines.append("| `kmeans`, `kmedoids` | from the raw samples, no tree |")
    lines.append("")
    lines.append(
        "`k` is the mutual-reachability k (FFCL's `k_nearest_neighbors`); the kNN and radius rows stay "
        "at k = 2. DBSCAN uses radius 0.5 and `min_samples` = 4, which matches the references' "
        "`min_pts` = 5 because FFCL's core test is strictly `size() > min_samples` and its buffer "
        "includes the query sample. HDBSCAN uses `min_cluster_size` = 20."
    )
    lines.append("")

    main_algorithms = [a for a in matrix.ROW_ORDER if a not in matrix.CAP_ALGORITHMS]
    for dim in matrix.DIMS:
        lines.append(f"## {dim}-D")
        lines.append("")
        for threads in matrix.THREADS:
            lines.append(f"### {threads} thread{'s' if threads > 1 else ''}")
            lines.append("")
            lines.append(table(cells, dim, threads, matrix.SIZES, main_algorithms))
            lines.append("")

    lines.append("## Capped rows, 5 000 samples")
    lines.append("")
    lines.append("The single-tree MST is quadratic in the sample count and KMedoids builds a full distance matrix, so both are measured at 5 000 samples only. The single-tree MST is at k = 2.")
    lines.append("")
    for threads in matrix.THREADS:
        lines.append(f"### {threads} thread{'s' if threads > 1 else ''}")
        lines.append("")
        lines.append("| dim | mst_single k=2 | kmedoids |")
        lines.append("|---|---|---|")
        for dim in matrix.DIMS:
            single = cells.get(("mst_single", 2, dim, matrix.CAP_SAMPLES, threads))
            medoids = cells.get(("kmedoids", 0, dim, matrix.CAP_SAMPLES, threads))
            lines.append(f"| {dim} | {fmt(single)} | {fmt(medoids)} |")
        lines.append("")

    lines.append("## What this replaced")
    lines.append("")
    lines.append(
        "The old `ffcl_benchmark all` mode and the `BoruvkasRunner` ad-hoc driver were removed. `all` "
        "re-ran every workload in one process and wrote a single `ffcl.json`, so one slow row could "
        "not be re-measured without redoing the rest; `BoruvkasRunner` only existed to feed a "
        "comparison script that is gone. The per-cell CLI replaces both: one key, one file."
    )
    lines.append("")

    lines.append("## Reproducing")
    lines.append("")
    lines.append("```sh")
    lines.append("# datasets, one directory per (samples, features) cell")
    lines.append("for n in 10000 5000; do")
    lines.append("  for d in 1 2 3 4 10; do")
    lines.append("    FFCL_MAKE_MNIST=0 FFCL_N_SAMPLES=$n FFCL_N_FEATURES=$d \\")
    lines.append("      FFCL_DATASETS_ROOT=benchmark/bin/datasets_n${n}_${d}d \\")
    lines.append("      python3 benchmark/scripts/MakeClusteringDatasets.py")
    lines.append("  done")
    lines.append("done")
    lines.append("")
    lines.append("cmake -B benchmark/build -DMODE=benchmark -DTHREADS_ENABLED=true . && cmake --build benchmark/build -j")
    lines.append("./benchmark/scripts/run_cells.sh benchmark/build          # -> benchmark/bin/results/cells/")
    lines.append("python3 benchmark/scripts/make_tables.py                 # -> benchmark/README.md")
    lines.append("```")
    lines.append("")
    lines.append("### Recomputing one cell")
    lines.append("")
    lines.append(
        "Every cell is independent. Copy its key from a table (the file name is the key) and run it "
        "alone; only that cell file is overwritten."
    )
    lines.append("")
    lines.append("```sh")
    lines.append("OMP_NUM_THREADS=1 OMP_PROC_BIND=true OMP_PLACES=cores \\")
    lines.append("  taskset -c 0 ./benchmark/build/ffcl_benchmark cell ffcl__hdbscan__k2__d2__n10000__t1__leaf33")
    lines.append("python3 benchmark/scripts/make_tables.py")
    lines.append("```")
    lines.append("")
    lines.append(
        "The key is `<library>__<algorithm>__k<k>__d<dim>__n<samples>__t<threads>__leaf<leaf>`. The "
        "file it writes is `benchmark/bin/results/cells/<key>.json`."
    )
    lines.append("")
    return "\n".join(lines)


def default_output_path():
    if platform.system() == "Linux":
        return README_PATH
    return os.path.join(BENCHMARK_DIR, "local_results.md")


def main():
    parser = argparse.ArgumentParser(description="Render FFCL standalone benchmark tables.")
    parser.add_argument("--from-snapshot", help="Render tables from a committed JSON snapshot.")
    parser.add_argument("--save-snapshot", help="Save loaded cell timings to a JSON snapshot.")
    parser.add_argument("--output", help="Output markdown path.")
    args = parser.parse_args()

    output_path = args.output or default_output_path()

    if args.from_snapshot:
        cells, meta = load_snapshot(args.from_snapshot)
        content = render_snapshot_report(cells, meta, args.from_snapshot, output_path)
    else:
        cells = load_cells(CELLS_DIR)
        if not cells:
            sys.exit(
                f"no cell files in {CELLS_DIR}\n"
                "Generate the datasets and run the cells first (see the Reproducing section of "
                "benchmark/README.md)."
            )
        if args.save_snapshot:
            save_snapshot(args.save_snapshot, cells)
        content = render_live_report(cells, output_path)

    with open(output_path, "w") as stream:
        stream.write(content)

    print(f"wrote {output_path}")


if __name__ == "__main__":
    main()
