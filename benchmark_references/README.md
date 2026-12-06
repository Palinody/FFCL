# FFCL against the reference libraries

FFCL against the reference libraries under `benchmark_references/`, at 10 000 samples, five feature counts, one and six threads. Every table is a pure function of the cell files; nothing is hand-edited.

## How to read this

- **CPU** Intel(R) Core(TM) i5-9600KF CPU @ 3.70GHz, 6 physical cores, 6 hardware threads (no SMT), governor `performance`.
- **Compiler** g++-16 (Ubuntu 16-20260315-1ubuntu1~22~ppa1) 16.0.1 20260315 (experimental) [trunk r16-8100-g3aca3bae8ee] for FFCL; the reference adapters build at `-O3 -march=native`.
- **Ratio convention**: every library cell is **library time ÷ FFCL time**. `< 1` means the library is faster, `> 1` means slower, and the FFCL column is `1.00`. The winner is the smallest ratio in the row, so `winner_ms = winner_ratio × ffcl_ms` recovers the winner's absolute time from the two cells shown.
- **Timing**: 3 tries per dataset; a cell is the geometric mean over the 7 datasets of the per-dataset mean, in ms. A multi-thread cell is the best of 3 whole runs, ranked by median.
- **Datasets**: the 7 generated sets, 10 000 samples each, at 1, 2, 3, 4 and 10 features. `kmedoids` and the single-tree MST are capped at 5 000 samples.
- **Leaf size**: each library's own default. FFCL's is `max(16, sqrt(n)/3)` — 33 at 10 000 samples — and the reference adapters use 40. mlpack's DBSCAN cannot be set and stays at its own 20; `clustering`'s DBSCAN honours 40 through its range-index template but its HDBSCAN MST backends hardcode 64 (Boruvka) and 16 (Prim); `eleobert` hardcodes 10.
- **Threads**: 1 and 6, pinned with `taskset` to one hardware thread per physical core, `OMP_NUM_THREADS` / `PARLAY_NUM_THREADS` set per row and the OpenMP threads bound with `OMP_PROC_BIND=true OMP_PLACES=cores`. pico_tree, mlpack and the Python rows are single-threaded by construction and appear in the one-thread tables only.
- **Cumulative rows**: every row is timed from the raw dataset to its own result, including the index build and, for the tree rows, the core distances and the MST. The two exceptions are the query-only `knn` and `radius` rows.
- **Conventions**: kNN 1 000 queries at k = 2; radius 1 000 queries at radius 0.5; DBSCAN radius 0.5 with `min_pts` = 5 (FFCL at `min_samples` = 4); HDBSCAN `min_cluster_size` = 20; KMeans 8 centroids; KMedoids 8 medoids, FasterPAM. `k` is the mutual-reachability k of the MST, dendrogram, condensed and HDBSCAN rows only. The KMeans rows are **not** a like-for-like workload — see the note under the tables.
- **† marks a partial row**: the library produces a result for the same stage but with a documented caveat. mlpack's MST is a plain Euclidean one, not a mutual-reachability one. Partial rows are shown but excluded from the winner column.
- **‡ marks a row with no complete reference cell**, so FFCL is the only entrant and the winner column is a dash rather than `ffcl`. That covers `mst_single` and `kmedoids`, which no measured reference implements, and `hdbscan`, where the only reference is partial (†). A † cell is shown but never wins. ArborX's and wangyiqiu's HDBSCAN stop at the dendrogram (no condensed tree, no flat labels), so their `hdbscan` cells are dashes rather than ratios against a shorter pipeline; the `dendrogram` and `condensed` rows are the like-for-like comparisons.
- **Snapshot, not a build artefact.** The tables describe one run on one machine. The cell files under `benchmark_references/bin/results/cells/` and `benchmark/bin/results/cells/` are gitignored, so a fresh clone cannot regenerate these numbers without re-running the cells. Any single cell can be recomputed with the per-cell command below and the whole document regenerated from the cell store.
- **References per family.** pico_tree and ArborX for build/kNN/radius, ArborX, pdbscan and eleobert for DBSCAN, ArborX and wangyiqiu for MST/dendrogram, mlpack and sklearn for KMeans. `clustering` (Lallapallooza) is the modern alternative measured across DBSCAN, the whole HDBSCAN family (MST, dendrogram, condensed, full labels) and KMeans; it is the only reference that completes `condensed` and the only full-HDBSCAN reference. KMedoids has no reference here. nanoflann, FLANN, scipy, the Python `hdbscan` and sklearn_extra still build and can be measured one cell at a time with the per-cell CLI below.
- **`wangyiqiu` is pargeo's `hdbscan`.** The column is the parallel HDBSCAN of Wang, Yu, Gu and Shun, *Fast Parallel Algorithms for Euclidean Minimum Spanning Tree and Hierarchical Spatial Clustering*, cloned from [github.com/wangyiqiu/hdbscan](https://github.com/wangyiqiu/hdbscan). Earlier revisions of this report labelled it `pargeo`, after the paper's implementation name, which readers did not recognise as a library; the id and the column now carry the repository owner. It computes the mutual-reachability MST and the single-linkage dendrogram, but no condensed tree and no flat labels, so its `hdbscan` cells are dashes and its `dendrogram` row is the like-for-like comparison.

## Tables

## 1-D

### 10000 samples, 1 thread

| workload | ffcl | pico | arborx | pdbscan | wangyiqiu | mlpack | sklearn | clustering | eleobert | winner |
|---|---|---|---|---|---|---|---|---|---|---|
| build | 1.00 (0.582911 ms) | 0.74 | 0.93 | — | — | — | — | — | — | **pico** (0.74×, 0.431285 ms) |
| knn | 1.00 (0.290554 ms) | 0.81 | 0.86 | — | — | — | — | — | — | **pico** (0.81×, 0.236524 ms) |
| radius | 1.00 (3.90 ms) | 0.80 | 1.98 | — | — | — | — | — | — | **pico** (0.80×, 3.12 ms) |
| dbscan | 1.00 (0.316718 ms) | — | 4.43 | — | — | — | — | 33.17 | — | **ffcl** (1.00×, 0.316718 ms) |
| mst k=2 | 1.00 (9.12 ms) | — | 1.11 | — | — | — | — | 2.24 | — | **ffcl** (1.00×, 9.12 ms) |
| mst k=5 | 1.00 (9.97 ms) | — | 1.02 | — | — | — | — | 1.87 | — | **ffcl** (1.00×, 9.97 ms) |
| mst k=10 | 1.00 (9.30 ms) | — | 1.30 | — | — | — | — | 2.03 | — | **ffcl** (1.00×, 9.30 ms) |
| dendrogram k=2 | 1.00 (9.85 ms) | — | 1.08 | — | — | — | — | 2.08 | — | **ffcl** (1.00×, 9.85 ms) |
| dendrogram k=5 | 1.00 (10.6 ms) | — | 1.01 | — | — | — | — | 1.77 | — | **ffcl** (1.00×, 10.6 ms) |
| dendrogram k=10 | 1.00 (9.99 ms) | — | 1.30 | — | — | — | — | 1.90 | — | **ffcl** (1.00×, 9.99 ms) |
| condensed k=2 | 1.00 (9.85 ms) | — | — | — | — | — | — | 2.21 | — | **ffcl** (1.00×, 9.85 ms) |
| condensed k=5 | 1.00 (10.7 ms) | — | — | — | — | — | — | 1.88 | — | **ffcl** (1.00×, 10.7 ms) |
| condensed k=10 | 1.00 (9.94 ms) | — | — | — | — | — | — | 2.00 | — | **ffcl** (1.00×, 9.94 ms) |
| hdbscan k=2 ‡ | 1.00 (10.1 ms) | — | — | — | — | — | — | 2.14 † | — | — |
| hdbscan k=5 ‡ | 1.00 (10.9 ms) | — | — | — | — | — | — | 1.81 † | — | — |
| hdbscan k=10 ‡ | 1.00 (10.1 ms) | — | — | — | — | — | — | 1.99 † | — | — |
| kmeans | 1.00 (2.69 ms) | — | — | — | — | 12.25 | 2.42 | 0.42 | — | **clustering** (0.42×, 1.13 ms) |

### 10000 samples, 6 threads

| workload | ffcl | pico | arborx | pdbscan | wangyiqiu | mlpack | sklearn | clustering | eleobert | winner |
|---|---|---|---|---|---|---|---|---|---|---|
| build | 1.00 (0.586374 ms) | — | 0.39 | — | — | — | — | — | — | **arborx** (0.39×, 0.225795 ms) |
| knn | 1.00 (0.062811 ms) | — | 1.61 | — | — | — | — | — | — | **ffcl** (1.00×, 0.062811 ms) |
| radius | 1.00 (0.724019 ms) | — | 2.54 | — | — | — | — | — | — | **ffcl** (1.00×, 0.724019 ms) |
| dbscan | 1.00 (0.413177 ms) | — | 2.39 | — | — | — | — | 8.56 | — | **ffcl** (1.00×, 0.413177 ms) |
| mst k=2 | 1.00 (3.78 ms) | — | 0.76 | — | — | — | — | 2.21 | — | **arborx** (0.76×, 2.88 ms) |
| mst k=5 | 1.00 (3.96 ms) | — | 0.63 | — | — | — | — | 2.04 | — | **arborx** (0.63×, 2.51 ms) |
| mst k=10 | 1.00 (3.72 ms) | — | 0.91 | — | — | — | — | 2.15 | — | **arborx** (0.91×, 3.39 ms) |
| dendrogram k=2 | 1.00 (4.75 ms) | — | 0.74 | — | — | — | — | 1.77 | — | **arborx** (0.74×, 3.51 ms) |
| dendrogram k=5 | 1.00 (4.64 ms) | — | 0.79 | — | — | — | — | 1.75 | — | **arborx** (0.79×, 3.65 ms) |
| dendrogram k=10 | 1.00 (4.29 ms) | — | 0.87 | — | — | — | — | 1.90 | — | **arborx** (0.87×, 3.72 ms) |
| condensed k=2 | 1.00 (4.54 ms) | — | — | — | — | — | — | 1.96 | — | **ffcl** (1.00×, 4.54 ms) |
| condensed k=5 | 1.00 (4.77 ms) | — | — | — | — | — | — | 1.78 | — | **ffcl** (1.00×, 4.77 ms) |
| condensed k=10 | 1.00 (4.46 ms) | — | — | — | — | — | — | 1.91 | — | **ffcl** (1.00×, 4.46 ms) |
| hdbscan k=2 ‡ | 1.00 (4.73 ms) | — | — | — | — | — | — | 1.90 † | — | — |
| hdbscan k=5 ‡ | 1.00 (4.80 ms) | — | — | — | — | — | — | 1.72 † | — | — |
| hdbscan k=10 ‡ | 1.00 (4.52 ms) | — | — | — | — | — | — | 1.89 † | — | — |
| kmeans | 1.00 (0.778261 ms) | — | — | — | — | — | — | 2.03 | — | **ffcl** (1.00×, 0.778261 ms) |

## 2-D

### 10000 samples, 1 thread

| workload | ffcl | pico | arborx | pdbscan | wangyiqiu | mlpack | sklearn | clustering | eleobert | winner |
|---|---|---|---|---|---|---|---|---|---|---|
| build | 1.00 (0.700335 ms) | 0.74 | 1.08 | — | — | — | — | — | — | **pico** (0.74×, 0.521147 ms) |
| knn | 1.00 (0.345487 ms) | 0.97 | 0.99 | — | — | — | — | — | — | **pico** (0.97×, 0.334724 ms) |
| radius | 1.00 (1.14 ms) | 0.73 | 1.61 | — | — | — | — | — | — | **pico** (0.73×, 0.836178 ms) |
| dbscan | 1.00 (1.72 ms) | — | 5.28 | 4.34 | — | — | — | 4.58 | 4.64 | **ffcl** (1.00×, 1.72 ms) |
| mst k=2 | 1.00 (15.9 ms) | — | 1.17 | — | 1.37 | — | — | 2.00 | — | **ffcl** (1.00×, 15.9 ms) |
| mst k=5 | 1.00 (16.5 ms) | — | 1.19 | — | 1.86 | — | — | 1.45 | — | **ffcl** (1.00×, 16.5 ms) |
| mst k=10 | 1.00 (15.1 ms) | — | 1.65 | — | 2.87 | — | — | 1.70 | — | **ffcl** (1.00×, 15.1 ms) |
| dendrogram k=2 | 1.00 (16.5 ms) | — | 1.16 | — | 1.36 | — | — | 1.96 | — | **ffcl** (1.00×, 16.5 ms) |
| dendrogram k=5 | 1.00 (17.2 ms) | — | 1.16 | — | 1.81 | — | — | 1.39 | — | **ffcl** (1.00×, 17.2 ms) |
| dendrogram k=10 | 1.00 (15.7 ms) | — | 1.61 | — | 2.80 | — | — | 1.64 | — | **ffcl** (1.00×, 15.7 ms) |
| condensed k=2 | 1.00 (16.6 ms) | — | — | — | — | — | — | 1.96 | — | **ffcl** (1.00×, 16.6 ms) |
| condensed k=5 | 1.00 (17.1 ms) | — | — | — | — | — | — | 1.40 | — | **ffcl** (1.00×, 17.1 ms) |
| condensed k=10 | 1.00 (15.7 ms) | — | — | — | — | — | — | 1.65 | — | **ffcl** (1.00×, 15.7 ms) |
| hdbscan k=2 ‡ | 1.00 (16.7 ms) | — | — | — | — | — | — | 1.95 † | — | — |
| hdbscan k=5 ‡ | 1.00 (17.3 ms) | — | — | — | — | — | — | 1.42 † | — | — |
| hdbscan k=10 ‡ | 1.00 (15.8 ms) | — | — | — | — | — | — | 1.69 † | — | — |
| kmeans | 1.00 (2.56 ms) | — | — | — | — | 11.36 | 3.19 | 0.57 | — | **clustering** (0.57×, 1.45 ms) |

### 10000 samples, 6 threads

| workload | ffcl | pico | arborx | pdbscan | wangyiqiu | mlpack | sklearn | clustering | eleobert | winner |
|---|---|---|---|---|---|---|---|---|---|---|
| build | 1.00 (0.660890 ms) | — | 0.62 | — | — | — | — | — | — | **arborx** (0.62×, 0.408250 ms) |
| knn | 1.00 (0.073404 ms) | — | 1.81 | — | — | — | — | — | — | **ffcl** (1.00×, 0.073404 ms) |
| radius | 1.00 (0.228696 ms) | — | 2.75 | — | — | — | — | — | — | **ffcl** (1.00×, 0.228696 ms) |
| dbscan | 1.00 (0.919389 ms) | — | 2.89 | 2.83 | — | — | — | 2.61 | — | **ffcl** (1.00×, 0.919389 ms) |
| mst k=2 | 1.00 (5.40 ms) | — | 0.93 | — | 1.37 | — | — | 2.24 | — | **arborx** (0.93×, 5.04 ms) |
| mst k=5 | 1.00 (5.35 ms) | — | 0.87 | — | 1.94 | — | — | 1.77 | — | **arborx** (0.87×, 4.66 ms) |
| mst k=10 | 1.00 (5.39 ms) | — | 1.15 | — | 2.49 | — | — | 1.86 | — | **ffcl** (1.00×, 5.39 ms) |
| dendrogram k=2 | 1.00 (6.07 ms) | — | 0.92 | — | 1.28 | — | — | 2.02 | — | **arborx** (0.92×, 5.60 ms) |
| dendrogram k=5 | 1.00 (6.13 ms) | — | 0.89 | — | 1.77 | — | — | 1.60 | — | **arborx** (0.89×, 5.43 ms) |
| dendrogram k=10 | 1.00 (6.26 ms) | — | 1.00 | — | 2.19 | — | — | 1.62 | — | **arborx** (1.00×, 6.23 ms) |
| condensed k=2 | 1.00 (5.97 ms) | — | — | — | — | — | — | 2.15 | — | **ffcl** (1.00×, 5.97 ms) |
| condensed k=5 | 1.00 (6.09 ms) | — | — | — | — | — | — | 1.67 | — | **ffcl** (1.00×, 6.09 ms) |
| condensed k=10 | 1.00 (6.35 ms) | — | — | — | — | — | — | 1.63 | — | **ffcl** (1.00×, 6.35 ms) |
| hdbscan k=2 ‡ | 1.00 (6.42 ms) | — | — | — | — | — | — | 2.03 † | — | — |
| hdbscan k=5 ‡ | 1.00 (6.09 ms) | — | — | — | — | — | — | 1.69 † | — | — |
| hdbscan k=10 ‡ | 1.00 (6.20 ms) | — | — | — | — | — | — | 1.66 † | — | — |
| kmeans | 1.00 (0.863383 ms) | — | — | — | — | — | — | 2.06 | — | **ffcl** (1.00×, 0.863383 ms) |

## 3-D

### 10000 samples, 1 thread

| workload | ffcl | pico | arborx | pdbscan | wangyiqiu | mlpack | sklearn | clustering | eleobert | winner |
|---|---|---|---|---|---|---|---|---|---|---|
| build | 1.00 (0.706395 ms) | 0.88 | 1.13 | — | — | — | — | — | — | **pico** (0.88×, 0.619013 ms) |
| knn | 1.00 (0.488768 ms) | 0.98 | 1.18 | — | — | — | — | — | — | **pico** (0.98×, 0.480274 ms) |
| radius | 1.00 (0.809732 ms) | 0.72 | 1.85 | — | — | — | — | — | — | **pico** (0.72×, 0.585029 ms) |
| dbscan | 1.00 (5.08 ms) | — | 2.57 | 2.51 | — | — | — | 1.25 | 1.02 | **ffcl** (1.00×, 5.08 ms) |
| mst k=2 | 1.00 (29.4 ms) | — | 1.20 | — | 1.37 | — | — | 1.61 | — | **ffcl** (1.00×, 29.4 ms) |
| mst k=5 | 1.00 (28.9 ms) | — | 1.30 | — | 2.15 | — | — | 1.09 | — | **ffcl** (1.00×, 28.9 ms) |
| mst k=10 | 1.00 (25.8 ms) | — | 1.88 | — | 3.44 | — | — | 1.38 | — | **ffcl** (1.00×, 25.8 ms) |
| dendrogram k=2 | 1.00 (29.9 ms) | — | 1.18 | — | 1.37 | — | — | 1.63 | — | **ffcl** (1.00×, 29.9 ms) |
| dendrogram k=5 | 1.00 (29.3 ms) | — | 1.30 | — | 2.15 | — | — | 1.09 | — | **ffcl** (1.00×, 29.3 ms) |
| dendrogram k=10 | 1.00 (26.5 ms) | — | 1.85 | — | 3.35 | — | — | 1.37 | — | **ffcl** (1.00×, 26.5 ms) |
| condensed k=2 | 1.00 (30.2 ms) | — | — | — | — | — | — | 1.57 | — | **ffcl** (1.00×, 30.2 ms) |
| condensed k=5 | 1.00 (29.4 ms) | — | — | — | — | — | — | 1.08 | — | **ffcl** (1.00×, 29.4 ms) |
| condensed k=10 | 1.00 (26.3 ms) | — | — | — | — | — | — | 1.38 | — | **ffcl** (1.00×, 26.3 ms) |
| hdbscan k=2 ‡ | 1.00 (30.2 ms) | — | — | — | — | — | — | 1.60 † | — | — |
| hdbscan k=5 ‡ | 1.00 (29.6 ms) | — | — | — | — | — | — | 1.07 † | — | — |
| hdbscan k=10 ‡ | 1.00 (26.5 ms) | — | — | — | — | — | — | 1.35 † | — | — |
| kmeans | 1.00 (4.73 ms) | — | — | — | — | 7.95 | 1.91 | 0.39 | — | **clustering** (0.39×, 1.83 ms) |

### 10000 samples, 6 threads

| workload | ffcl | pico | arborx | pdbscan | wangyiqiu | mlpack | sklearn | clustering | eleobert | winner |
|---|---|---|---|---|---|---|---|---|---|---|
| build | 1.00 (0.695504 ms) | — | 0.48 | — | — | — | — | — | — | **arborx** (0.48×, 0.337164 ms) |
| knn | 1.00 (0.100789 ms) | — | 1.71 | — | — | — | — | — | — | **ffcl** (1.00×, 0.100789 ms) |
| radius | 1.00 (0.142516 ms) | — | 2.98 | — | — | — | — | — | — | **ffcl** (1.00×, 0.142516 ms) |
| dbscan | 1.00 (2.94 ms) | — | 1.37 | 1.27 | — | — | — | 0.65 | — | **clustering** (0.65×, 1.91 ms) |
| mst k=2 | 1.00 (8.25 ms) | — | 0.98 | — | 1.51 | — | — | 1.72 | — | **arborx** (0.98×, 8.09 ms) |
| mst k=5 | 1.00 (7.78 ms) | — | 1.07 | — | 2.45 | — | — | 1.36 | — | **ffcl** (1.00×, 7.78 ms) |
| mst k=10 | 1.00 (7.36 ms) | — | 1.39 | — | 3.46 | — | — | 1.63 | — | **ffcl** (1.00×, 7.36 ms) |
| dendrogram k=2 | 1.00 (8.60 ms) | — | 0.96 | — | 1.50 | — | — | 1.71 | — | **arborx** (0.96×, 8.23 ms) |
| dendrogram k=5 | 1.00 (8.44 ms) | — | 1.05 | — | 2.30 | — | — | 1.27 | — | **ffcl** (1.00×, 8.44 ms) |
| dendrogram k=10 | 1.00 (8.19 ms) | — | 1.31 | — | 3.13 | — | — | 1.48 | — | **ffcl** (1.00×, 8.19 ms) |
| condensed k=2 | 1.00 (8.61 ms) | — | — | — | — | — | — | 3.24 | — | **ffcl** (1.00×, 8.61 ms) |
| condensed k=5 | 1.00 (8.40 ms) | — | — | — | — | — | — | 2.14 | — | **ffcl** (1.00×, 8.40 ms) |
| condensed k=10 | 1.00 (8.10 ms) | — | — | — | — | — | — | 2.37 | — | **ffcl** (1.00×, 8.10 ms) |
| hdbscan k=2 ‡ | 1.00 (8.57 ms) | — | — | — | — | — | — | 2.97 † | — | — |
| hdbscan k=5 ‡ | 1.00 (8.49 ms) | — | — | — | — | — | — | 2.05 † | — | — |
| hdbscan k=10 ‡ | 1.00 (8.19 ms) | — | — | — | — | — | — | 2.31 † | — | — |
| kmeans | 1.00 (1.04 ms) | — | — | — | — | — | — | 8.04 | — | **ffcl** (1.00×, 1.04 ms) |

## 4-D

### 10000 samples, 1 thread

| workload | ffcl | pico | arborx | pdbscan | wangyiqiu | mlpack | sklearn | clustering | eleobert | winner |
|---|---|---|---|---|---|---|---|---|---|---|
| build | 1.00 (0.744544 ms) | 0.84 | 1.14 | — | — | — | — | — | — | **pico** (0.84×, 0.628631 ms) |
| knn | 1.00 (0.802636 ms) | 0.86 | 1.22 | — | — | — | — | — | — | **pico** (0.86×, 0.692157 ms) |
| radius | 1.00 (0.668637 ms) | 0.67 | 1.74 | — | — | — | — | — | — | **pico** (0.67×, 0.451045 ms) |
| dbscan | 1.00 (7.59 ms) | — | 1.44 | 1.60 | — | — | — | 0.91 | — | **clustering** (0.91×, 6.91 ms) |
| mst k=2 | 1.00 (58.4 ms) | — | 1.04 | — | 1.26 | — | — | 1.02 | — | **ffcl** (1.00×, 58.4 ms) |
| mst k=5 | 1.00 (54.2 ms) | — | 1.24 | — | 1.99 | — | — | 0.71 | — | **clustering** (0.71×, 38.4 ms) |
| mst k=10 | 1.00 (49.3 ms) | — | 1.71 | — | 3.45 | — | — | 0.89 | — | **clustering** (0.89×, 43.8 ms) |
| dendrogram k=2 | 1.00 (59.5 ms) | — | 1.02 | — | 1.23 | — | — | 0.94 | — | **clustering** (0.94×, 56.2 ms) |
| dendrogram k=5 | 1.00 (55.3 ms) | — | 1.21 | — | 1.96 | — | — | 0.67 | — | **clustering** (0.67×, 37.2 ms) |
| dendrogram k=10 | 1.00 (49.0 ms) | — | 1.74 | — | 3.50 | — | — | 0.87 | — | **clustering** (0.87×, 42.6 ms) |
| condensed k=2 | 1.00 (59.0 ms) | — | — | — | — | — | — | 1.02 | — | **ffcl** (1.00×, 59.0 ms) |
| condensed k=5 | 1.00 (55.0 ms) | — | — | — | — | — | — | 0.70 | — | **clustering** (0.70×, 38.8 ms) |
| condensed k=10 | 1.00 (49.2 ms) | — | — | — | — | — | — | 0.90 | — | **clustering** (0.90×, 44.1 ms) |
| hdbscan k=2 ‡ | 1.00 (59.8 ms) | — | — | — | — | — | — | 1.01 † | — | — |
| hdbscan k=5 ‡ | 1.00 (55.1 ms) | — | — | — | — | — | — | 0.71 † | — | — |
| hdbscan k=10 ‡ | 1.00 (49.1 ms) | — | — | — | — | — | — | 0.90 † | — | — |
| kmeans | 1.00 (5.54 ms) | — | — | — | — | 8.07 | 1.84 | 0.60 | — | **clustering** (0.60×, 3.30 ms) |

### 10000 samples, 6 threads

| workload | ffcl | pico | arborx | pdbscan | wangyiqiu | mlpack | sklearn | clustering | eleobert | winner |
|---|---|---|---|---|---|---|---|---|---|---|
| build | 1.00 (0.737309 ms) | — | 0.58 | — | — | — | — | — | — | **arborx** (0.58×, 0.425453 ms) |
| knn | 1.00 (0.210015 ms) | — | 1.26 | — | — | — | — | — | — | **ffcl** (1.00×, 0.210015 ms) |
| radius | 1.00 (0.129315 ms) | — | 2.52 | — | — | — | — | — | — | **ffcl** (1.00×, 0.129315 ms) |
| dbscan | 1.00 (2.91 ms) | — | 1.19 | 1.23 | — | — | — | 2.47 | — | **ffcl** (1.00×, 2.91 ms) |
| mst k=2 | 1.00 (14.1 ms) | — | 0.91 | — | 1.46 | — | — | 2.28 | — | **arborx** (0.91×, 12.9 ms) |
| mst k=5 | 1.00 (15.0 ms) | — | 0.93 | — | 1.99 | — | — | 1.38 | — | **arborx** (0.93×, 14.0 ms) |
| mst k=10 | 1.00 (13.0 ms) | — | 1.36 | — | 3.50 | — | — | 1.75 | — | **ffcl** (1.00×, 13.0 ms) |
| dendrogram k=2 | 1.00 (14.8 ms) | — | 0.92 | — | 1.45 | — | — | 1.08 | — | **arborx** (0.92×, 13.7 ms) |
| dendrogram k=5 | 1.00 (14.7 ms) | — | 1.01 | — | 2.05 | — | — | 0.79 | — | **clustering** (0.79×, 11.7 ms) |
| dendrogram k=10 | 1.00 (13.7 ms) | — | 1.35 | — | 3.32 | — | — | 0.95 | — | **clustering** (0.95×, 13.0 ms) |
| condensed k=2 | 1.00 (15.8 ms) | — | — | — | — | — | — | 1.89 | — | **ffcl** (1.00×, 15.8 ms) |
| condensed k=5 | 1.00 (15.4 ms) | — | — | — | — | — | — | 1.28 | — | **ffcl** (1.00×, 15.4 ms) |
| condensed k=10 | 1.00 (13.0 ms) | — | — | — | — | — | — | 1.76 | — | **ffcl** (1.00×, 13.0 ms) |
| hdbscan k=2 ‡ | 1.00 (14.3 ms) | — | — | — | — | — | — | 2.42 † | — | — |
| hdbscan k=5 ‡ | 1.00 (15.2 ms) | — | — | — | — | — | — | 1.56 † | — | — |
| hdbscan k=10 ‡ | 1.00 (12.9 ms) | — | — | — | — | — | — | 1.59 † | — | — |
| kmeans | 1.00 (1.41 ms) | — | — | — | — | — | — | 6.59 | — | **ffcl** (1.00×, 1.41 ms) |

## 10-D

### 10000 samples, 1 thread

| workload | ffcl | pico | arborx | pdbscan | wangyiqiu | mlpack | sklearn | clustering | eleobert | winner |
|---|---|---|---|---|---|---|---|---|---|---|
| build | 1.00 (0.920937 ms) | 1.15 | 1.33 | — | — | — | — | — | — | **ffcl** (1.00×, 0.920937 ms) |
| knn | 1.00 (14.0 ms) | 0.77 | 1.14 | — | — | — | — | — | — | **pico** (0.77×, 10.8 ms) |
| radius | 1.00 (0.931731 ms) | 0.67 | 1.70 | — | — | — | — | — | — | **pico** (0.67×, 0.622835 ms) |
| dbscan | 1.00 (10.2 ms) | — | — | 1.90 | — | — | — | 1.69 | — | **ffcl** (1.00×, 10.2 ms) |
| mst k=2 | 1.00 (539 ms) | — | 1.63 | — | 5.03 | — | — | 0.39 | — | **clustering** (0.39×, 212 ms) |
| mst k=5 | 1.00 (494 ms) | — | 1.88 | — | — | — | — | 0.27 | — | **clustering** (0.27×, 136 ms) |
| mst k=10 | 1.00 (431 ms) | — | 2.32 | — | — | — | — | 0.35 | — | **clustering** (0.35×, 150 ms) |
| dendrogram k=2 | 1.00 (555 ms) | — | 1.58 | — | 4.89 | — | — | 0.37 | — | **clustering** (0.37×, 207 ms) |
| dendrogram k=5 | 1.00 (496 ms) | — | 1.87 | — | — | — | — | 0.26 | — | **clustering** (0.26×, 130 ms) |
| dendrogram k=10 | 1.00 (436 ms) | — | 2.30 | — | — | — | — | 0.34 | — | **clustering** (0.34×, 147 ms) |
| condensed k=2 | 1.00 (550 ms) | — | — | — | — | — | — | 0.39 | — | **clustering** (0.39×, 213 ms) |
| condensed k=5 | 1.00 (498 ms) | — | — | — | — | — | — | 0.27 | — | **clustering** (0.27×, 134 ms) |
| condensed k=10 | 1.00 (427 ms) | — | — | — | — | — | — | 0.35 | — | **clustering** (0.35×, 150 ms) |
| hdbscan k=2 ‡ | 1.00 (556 ms) | — | — | — | — | — | — | 0.38 † | — | — |
| hdbscan k=5 ‡ | 1.00 (484 ms) | — | — | — | — | — | — | 0.28 † | — | — |
| hdbscan k=10 ‡ | 1.00 (421 ms) | — | — | — | — | — | — | 0.36 † | — | — |
| kmeans | 1.00 (13.5 ms) | — | — | — | — | 6.10 | 1.01 | 0.59 | — | **clustering** (0.59×, 7.98 ms) |

### 10000 samples, 6 threads

| workload | ffcl | pico | arborx | pdbscan | wangyiqiu | mlpack | sklearn | clustering | eleobert | winner |
|---|---|---|---|---|---|---|---|---|---|---|
| build | 1.00 (0.914401 ms) | — | 0.67 | — | — | — | — | — | — | **arborx** (0.67×, 0.615851 ms) |
| knn | 1.00 (2.49 ms) | — | 1.38 | — | — | — | — | — | — | **ffcl** (1.00×, 2.49 ms) |
| radius | 1.00 (0.165380 ms) | — | 2.34 | — | — | — | — | — | — | **ffcl** (1.00×, 0.165380 ms) |
| dbscan | 1.00 (4.08 ms) | — | — | 1.16 | — | — | — | 3.01 | — | **ffcl** (1.00×, 4.08 ms) |
| mst k=2 | 1.00 (117 ms) | — | 1.56 | — | 5.56 | — | — | 0.72 | — | **clustering** (0.72×, 83.8 ms) |
| mst k=5 | 1.00 (102 ms) | — | 1.83 | — | — | — | — | 0.45 | — | **clustering** (0.45×, 46.3 ms) |
| mst k=10 | 1.00 (87.9 ms) | — | 2.31 | — | — | — | — | 0.58 | — | **clustering** (0.58×, 50.6 ms) |
| dendrogram k=2 | 1.00 (124 ms) | — | 1.47 | — | 5.19 | — | — | 0.40 | — | **clustering** (0.40×, 50.2 ms) |
| dendrogram k=5 | 1.00 (104 ms) | — | 1.81 | — | — | — | — | 0.29 | — | **clustering** (0.29×, 29.5 ms) |
| dendrogram k=10 | 1.00 (89.0 ms) | — | 2.25 | — | — | — | — | 0.36 | — | **clustering** (0.36×, 32.5 ms) |
| condensed k=2 | 1.00 (118 ms) | — | — | — | — | — | — | 0.68 | — | **clustering** (0.68×, 79.7 ms) |
| condensed k=5 | 1.00 (103 ms) | — | — | — | — | — | — | 0.45 | — | **clustering** (0.45×, 46.2 ms) |
| condensed k=10 | 1.00 (89.0 ms) | — | — | — | — | — | — | 0.55 | — | **clustering** (0.55×, 49.1 ms) |
| hdbscan k=2 ‡ | 1.00 (119 ms) | — | — | — | — | — | — | 0.72 † | — | — |
| hdbscan k=5 ‡ | 1.00 (104 ms) | — | — | — | — | — | — | 0.44 † | — | — |
| hdbscan k=10 ‡ | 1.00 (89.1 ms) | — | — | — | — | — | — | 0.55 † | — | — |
| kmeans | 1.00 (2.80 ms) | — | — | — | — | — | — | 6.62 | — | **ffcl** (1.00×, 2.80 ms) |

## KMeans: what each side actually runs

The `kmeans` rows are the one place the two sides do not run the same workload, so the ratios are indicative rather than like-for-like. All three use 8 centroids and minimise the same Lloyd objective, but:

| | initial centroids | iteration cap | convergence test | precision |
|---|---|---|---|---|
| FFCL | k-means++, `n_init` = 1 | `max_iter` = 100 | centroids unchanged (tolerance 0) | float |
| sklearn | k-means++, `n_init` = 1 | `max_iter` = 100 | centroid shift ≤ `tol` = 1e-4 | double |
| mlpack | random sampled points (`SampleInitialization`, the `mlpack::KMeans<>` default — **not** k-means++) | `max_iterations` = 1000 | centroid shift norm ≤ 1e-5 | double |
| clustering | greedy k-means++, `n_init` = 1, seed 42 | `max_iter` = 100 | centroid shift ≤ `tol` = 1e-4 (relative to mean column variance) | float |

FFCL and sklearn therefore agree on the starting centroids and the cap, and differ only in the stopping rule (exact equality against 1e-4) and in precision. mlpack starts from a different set of centroids and is capped ten times higher, so its ratio measures a different search rather than a faster implementation of the same one. `clustering` pins the greedy k-means++ seeder (its AutoSeeder would switch to AFK-MC2 above its shape thresholds) and so agrees with FFCL and sklearn on the starting centroids and the cap, differing only in the tolerance. FFCL also runs Hamerly's accelerated iteration where the references run plain Lloyd; that changes the cost per iteration, not the result. The adapters were left at each library's own defaults rather than retuned, and the cells were not re-run for this note.

## Capped rows, 5 000 samples

The single-tree MST is quadratic in the sample count and KMedoids builds a full distance matrix, so both are measured at 5 000 samples only. The single-tree MST is at k = 2. Neither has a reference in this pass, so both rows are FFCL-only (‡).

### 1 thread

| dim | workload | ffcl | pico | arborx | pdbscan | wangyiqiu | mlpack | sklearn | clustering | eleobert | winner |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | mst_single k=2 ‡ | 1.00 (28.2 ms) | — | — | — | — | — | — | — | — | — |
| 1 | kmedoids ‡ | 1.00 (243 ms) | — | — | — | — | — | — | — | — | — |
| 2 | mst_single k=2 ‡ | 1.00 (15.2 ms) | — | — | — | — | — | — | — | — | — |
| 2 | kmedoids ‡ | 1.00 (205 ms) | — | — | — | — | — | — | — | — | — |
| 3 | mst_single k=2 ‡ | 1.00 (27.3 ms) | — | — | — | — | — | — | — | — | — |
| 3 | kmedoids ‡ | 1.00 (219 ms) | — | — | — | — | — | — | — | — | — |
| 4 | mst_single k=2 ‡ | 1.00 (53.4 ms) | — | — | — | — | — | — | — | — | — |
| 4 | kmedoids ‡ | 1.00 (206 ms) | — | — | — | — | — | — | — | — | — |
| 10 | mst_single k=2 ‡ | 1.00 (283 ms) | — | — | — | — | — | — | — | — | — |
| 10 | kmedoids ‡ | 1.00 (222 ms) | — | — | — | — | — | — | — | — | — |

### 6 threads

| dim | workload | ffcl | pico | arborx | pdbscan | wangyiqiu | mlpack | sklearn | clustering | eleobert | winner |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | mst_single k=2 ‡ | 1.00 (28.1 ms) | — | — | — | — | — | — | — | — | — |
| 1 | kmedoids ‡ | 1.00 (78.0 ms) | — | — | — | — | — | — | — | — | — |
| 2 | mst_single k=2 ‡ | 1.00 (14.1 ms) | — | — | — | — | — | — | — | — | — |
| 2 | kmedoids ‡ | 1.00 (75.4 ms) | — | — | — | — | — | — | — | — | — |
| 3 | mst_single k=2 ‡ | 1.00 (25.9 ms) | — | — | — | — | — | — | — | — | — |
| 3 | kmedoids ‡ | 1.00 (77.0 ms) | — | — | — | — | — | — | — | — | — |
| 4 | mst_single k=2 ‡ | 1.00 (49.7 ms) | — | — | — | — | — | — | — | — | — |
| 4 | kmedoids ‡ | 1.00 (74.8 ms) | — | — | — | — | — | — | — | — | — |
| 10 | mst_single k=2 ‡ | 1.00 (245 ms) | — | — | — | — | — | — | — | — | — |
| 10 | kmedoids ‡ | 1.00 (71.6 ms) | — | — | — | — | — | — | — | — | — |

## Findings

FFCL is fastest in **71 of 140** comparable cells, median rank **1**, median **1.25×** off the best measured library.

The other **50** rows (‡) have no complete reference cell, so FFCL is the only entrant and the winner column is a dash rather than `ffcl`. They are excluded from the ranks below, which compare measured libraries only.

| workload | FFCL median rank | fastest measured reference |
|---|---|---|
| build | 2 | arborx (5/10) |
| knn | 2 | pico (5/10) |
| radius | 2 | pico (5/10) |
| dbscan | 1 | clustering (4/10) |
| mst | 2 | arborx (19/30) |
| dendrogram | 2 | arborx (17/30) |
| condensed | 1 | clustering (30/30) |
| kmeans | 2 | clustering (10/10) |

### By workload

| workload | against | mean ratio (library ÷ FFCL) | cells |
|---|---|---|---|
| build | pico | 0.86× | 5 |
| build | arborx | 0.77× | 10 |
| knn | pico | 0.88× | 5 |
| knn | arborx | 1.28× | 10 |
| radius | pico | 0.72× | 5 |
| radius | arborx | 2.16× | 10 |
| dbscan | arborx | 2.36× | 8 |
| dbscan | pdbscan | 1.90× | 8 |
| dbscan | eleobert | 2.18× | 2 |
| dbscan | clustering | 2.82× | 10 |
| mst | arborx | 1.24× | 30 |
| mst | wangyiqiu | 2.29× | 20 |
| mst | clustering | 1.24× | 30 |
| dendrogram | arborx | 1.23× | 30 |
| dendrogram | wangyiqiu | 2.21× | 20 |
| dendrogram | clustering | 1.05× | 30 |
| condensed | clustering | 1.26× | 30 |
| kmeans | mlpack | 8.85× | 5 |
| kmeans | sklearn | 1.94× | 5 |
| kmeans | clustering | 1.47× | 10 |

A ratio below 1 means FFCL is faster than that library on those rows, above 1 slower — the same direction as the tables.

Cells where a measured reference is more than 1.5× faster than FFCL (ratio < 0.67):

| library | row | samples | features | threads | ratio |
|---|---|---|---|---|---|
| clustering | dendrogram k=5 | 10000 | 10 | 1 | 0.26 |
| clustering | condensed k=5 | 10000 | 10 | 1 | 0.27 |
| clustering | mst k=5 | 10000 | 10 | 1 | 0.27 |
| clustering | dendrogram k=5 | 10000 | 10 | 6 | 0.29 |
| clustering | dendrogram k=10 | 10000 | 10 | 1 | 0.34 |
| clustering | mst k=10 | 10000 | 10 | 1 | 0.35 |
| clustering | condensed k=10 | 10000 | 10 | 1 | 0.35 |
| clustering | dendrogram k=10 | 10000 | 10 | 6 | 0.36 |
| clustering | dendrogram k=2 | 10000 | 10 | 1 | 0.37 |
| arborx | build | 10000 | 1 | 6 | 0.39 |
| clustering | kmeans | 10000 | 3 | 1 | 0.39 |
| clustering | condensed k=2 | 10000 | 10 | 1 | 0.39 |
| clustering | mst k=2 | 10000 | 10 | 1 | 0.39 |
| clustering | dendrogram k=2 | 10000 | 10 | 6 | 0.40 |
| clustering | kmeans | 10000 | 1 | 1 | 0.42 |

## What this replaced

The two former reports, `ffcl-benchmark-report.md` (the scaling matrix) and `ffcl-nine-steps-report.md` (the before/after of the nine upstream-gap changes), were folded into this one document and deleted. The scaling matrix is the tables above; the nine-steps before/after numbers belonged to a different branch and are not reproducible from this checkout, so they are not carried over as a table.
The old runners and aggregators (`run_references.sh`, `run_ffcl_dbscan4.sh`, `run_wangyiqiu_matrix.sh`, `run_matrix.sh`, `aggregate_references.py`, `aggregate_wangyiqiu_matrix.py`, `CompareHDBSCAN.py` and the `BoruvkasRunner` driver) were removed: they each re-ran a whole matrix and merged ad-hoc files, which the per-cell CLI and the cell store replace. One cell is now one command and one file.

## Reproducing

```sh
# datasets
for d in 1 2 3 4 10; do
  FFCL_MAKE_MNIST=0 FFCL_N_SAMPLES=10000 FFCL_N_FEATURES=$d \
    FFCL_DATASETS_ROOT=benchmark/bin/datasets_n10000_${d}d \
    python3 benchmark/scripts/MakeClusteringDatasets.py
done
for d in 1 2 3 4 10; do
  FFCL_MAKE_MNIST=0 FFCL_N_SAMPLES=5000 FFCL_N_FEATURES=$d \
    FFCL_DATASETS_ROOT=benchmark/bin/datasets_n5000_${d}d \
    python3 benchmark/scripts/MakeClusteringDatasets.py
done

# FFCL cells
cmake -B benchmark/build -DMODE=benchmark -DTHREADS_ENABLED=true . && cmake --build benchmark/build -j
./benchmark/scripts/run_cells.sh benchmark/build

# reference cells
cmake -B benchmark_references/build benchmark_references && cmake --build benchmark_references/build -j
./benchmark_references/scripts/run_cells.sh benchmark_references/build

python3 benchmark_references/scripts/make_tables.py   # -> benchmark_references/README.md
```

The Python rows need numpy, scipy, scikit-learn, hdbscan and scikit-learn-extra. The runner uses `benchmark_references/.venv/bin/python` when it exists, else `FFCL_PYTHON`.

### Recomputing one cell

Every cell is independent and its file name is its key. Copy a key from a table and run it alone; only that cell file is overwritten, then the table is rebuilt from all of them. This is also how the libraries left out of this pass are measured.

```sh
# FFCL
OMP_NUM_THREADS=1 OMP_PROC_BIND=true OMP_PLACES=cores \
  taskset -c 0 ./benchmark/build/ffcl_benchmark cell ffcl__hdbscan__k2__d2__n10000__t1__leaf33

# a C++ reference
OMP_NUM_THREADS=1 taskset -c 0 ./benchmark_references/build/refbench_nanoflann \
  --cell nanoflann__knn__k0__d2__n10000__t1__leaf40

# a Python reference
benchmark_references/.venv/bin/python benchmark_references/scripts/benchmark_reference.py \
  --cell hdbscan__hdbscan__k2__d2__n10000__t1__leaf40

python3 benchmark_references/scripts/make_tables.py
```

The key is `<library>__<algorithm>__k<k>__d<dim>__n<samples>__t<threads>__leaf<leaf>`.

## Cells that are empty on purpose

A dash means the library cannot produce that cell, or was deliberately not measured there. The reason is recorded here rather than in the cell.

| library | empty cells | reason |
|---|---|---|
| wangyiqiu | 1-D; 10-D at k = 5 and k = 10 | instantiates `hdbscan<dim>()` for dim 2 to 20; its WSPD collapses at 10 features, so only k = 2 is measured there |
| pdbscan | 1-D | the grid needs two features |
| arborx | dbscan at 10-D | the DBSCAN backend is grid based and refuses more than a handful of dimensions |
| arborx | hdbscan (every cell) | stops at the dendrogram, no flat labels |
| wangyiqiu | hdbscan (every cell) | stops at the dendrogram, no flat labels |
| eleobert | 1-D, 4-D, 10-D | `point2`/`point3` point types, 2-D and 3-D only |
| eleobert | 6 threads | sequential, no thread knob |
| pico | 6 threads | single-threaded by construction |
| mlpack | 6 threads | single-threaded by construction |
| sklearn | 6 threads | single-threaded by construction |
| clustering | none | covers every measured dimension and stage, at one and six threads |

## Caveats

- **mlpack's MST is a plain Euclidean MST**, not a mutual-reachability one, so its row is marked †.
- **ArborX's HDBSCAN stops at the dendrogram** (no flat-cluster extraction) and **wangyiqiu's stops at the dendrogram** (no condensed tree, no labels). Neither computes HDBSCAN, so their `hdbscan` cells are dashes rather than daggers: a ratio there would claim a result they never produced. They are compared in the `dendrogram` and `condensed` rows instead, which all complete.
- **`clustering`'s HDBSCAN has no `allow_single_cluster` switch.** FFCL (like the Python `hdbscan` package) can return the root as one cluster; `clustering`'s EOM pass never selects the root, so on uniform data it splits into many small clusters where FFCL returns one. Its `hdbscan` row is therefore marked † and excluded from the winner; the cluster counts agree on the structured datasets. The `condensed` row has no extraction step and is a full comparison.
- **`eleobert` is sequential and 2-D/3-D only.** It has no thread knob and its point types are `point2`/`point3`, so it appears in the one-thread tables at 2-D and 3-D only.
- **Precision.** FFCL's benchmark, the Python references and `clustering` all run in `float`; ArborX is `float` by construction (`ArborX::Point<D>` and its hardcoded `float` core distances). The C++ adapters convert the double dataset files once, outside the timed region. `eleobert` is `float` only. The tree rows therefore compare like with like.
- **One executable per library**, because linking mlpack/armadillo next to nanoflann slowed the nanoflann 4-D kNN loop by 26%, and pdbscan and wangyiqiu vendor clashing parlay schedulers.

