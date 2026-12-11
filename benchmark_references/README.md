# FFCL against the reference libraries

FFCL against the reference libraries under `benchmark_references/`, at 10 000 samples, five feature counts, one and six threads. Every table is a pure function of the cell files; nothing is hand-edited.

For Apple Silicon results (503 cells on Apple M3 Pro, macOS arm64), see [`benchmark_references/apple_m3_pro_macos.md`](apple_m3_pro_macos.md).

## How to read this

- **CPU** Intel(R) Core(TM) i5-9600KF CPU @ 3.70GHz, 6 physical cores, 6 hardware threads (no SMT), governor `performance`.
- **Compiler** c++ (Ubuntu 11.4.0-1ubuntu1~22.04.3) 11.4.0 for FFCL; the reference adapters build at `-O3 -march=native`.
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
| build | 1.00 (0.621801 ms) | 0.70 | 0.88 | — | — | — | — | — | — | **pico** (0.70×, 0.433706 ms) |
| knn | 1.00 (0.275684 ms) | 0.84 | 0.86 | — | — | — | — | — | — | **pico** (0.84×, 0.231557 ms) |
| radius | 1.00 (6.61 ms) | 0.48 | 1.15 | — | — | — | — | — | — | **pico** (0.48×, 3.15 ms) |
| dbscan | 1.00 (0.321172 ms) | — | 4.33 | — | — | — | — | 32.00 | — | **ffcl** (1.00×, 0.321172 ms) |
| mst k=2 | 1.00 (7.97 ms) | — | 1.26 | — | — | — | — | 2.65 | — | **ffcl** (1.00×, 7.97 ms) |
| mst k=5 | 1.00 (9.07 ms) | — | 1.12 | — | — | — | — | 2.15 | — | **ffcl** (1.00×, 9.07 ms) |
| mst k=10 | 1.00 (8.75 ms) | — | 1.38 | — | — | — | — | 2.26 | — | **ffcl** (1.00×, 8.75 ms) |
| dendrogram k=2 | 1.00 (8.63 ms) | — | 1.23 | — | — | — | — | 2.38 | — | **ffcl** (1.00×, 8.63 ms) |
| dendrogram k=5 | 1.00 (9.74 ms) | — | 1.11 | — | — | — | — | 1.94 | — | **ffcl** (1.00×, 9.74 ms) |
| dendrogram k=10 | 1.00 (9.31 ms) | — | 1.37 | — | — | — | — | 2.03 | — | **ffcl** (1.00×, 9.31 ms) |
| condensed k=2 | 1.00 (8.69 ms) | — | — | — | — | — | — | 2.48 | — | **ffcl** (1.00×, 8.69 ms) |
| condensed k=5 | 1.00 (9.74 ms) | — | — | — | — | — | — | 2.04 | — | **ffcl** (1.00×, 9.74 ms) |
| condensed k=10 | 1.00 (9.41 ms) | — | — | — | — | — | — | 2.15 | — | **ffcl** (1.00×, 9.41 ms) |
| hdbscan k=2 ‡ | 1.00 (8.79 ms) | — | — | — | — | — | — | 2.48 † | — | — |
| hdbscan k=5 ‡ | 1.00 (9.92 ms) | — | — | — | — | — | — | 2.03 † | — | — |
| hdbscan k=10 ‡ | 1.00 (9.46 ms) | — | — | — | — | — | — | 2.15 † | — | — |
| kmeans | 1.00 (2.62 ms) | — | — | — | — | 12.21 | 2.57 | 0.42 | — | **clustering** (0.42×, 1.11 ms) |

### 10000 samples, 6 threads

| workload | ffcl | pico | arborx | pdbscan | wangyiqiu | mlpack | sklearn | clustering | eleobert | winner |
|---|---|---|---|---|---|---|---|---|---|---|
| build | 1.00 (0.612198 ms) | — | 0.46 | — | — | — | — | — | — | **arborx** (0.46×, 0.279948 ms) |
| knn | 1.00 (0.063957 ms) | — | 1.71 | — | — | — | — | — | — | **ffcl** (1.00×, 0.063957 ms) |
| radius | 1.00 (1.52 ms) | — | 1.21 | — | — | — | — | — | — | **ffcl** (1.00×, 1.52 ms) |
| dbscan | 1.00 (0.397841 ms) | — | 2.64 | — | — | — | — | 9.29 | — | **ffcl** (1.00×, 0.397841 ms) |
| mst k=2 | 1.00 (3.88 ms) | — | 0.65 | — | — | — | — | 2.20 | — | **arborx** (0.65×, 2.51 ms) |
| mst k=5 | 1.00 (4.21 ms) | — | 0.65 | — | — | — | — | 1.90 | — | **arborx** (0.65×, 2.72 ms) |
| mst k=10 | 1.00 (3.94 ms) | — | 0.75 | — | — | — | — | 2.07 | — | **arborx** (0.75×, 2.97 ms) |
| dendrogram k=2 | 1.00 (4.53 ms) | — | 0.72 | — | — | — | — | 1.80 | — | **arborx** (0.72×, 3.24 ms) |
| dendrogram k=5 | 1.00 (4.55 ms) | — | 0.76 | — | — | — | — | 1.77 | — | **arborx** (0.76×, 3.48 ms) |
| dendrogram k=10 | 1.00 (4.41 ms) | — | 0.82 | — | — | — | — | 1.82 | — | **arborx** (0.82×, 3.63 ms) |
| condensed k=2 | 1.00 (4.62 ms) | — | — | — | — | — | — | 1.93 | — | **ffcl** (1.00×, 4.62 ms) |
| condensed k=5 | 1.00 (4.63 ms) | — | — | — | — | — | — | 1.90 | — | **ffcl** (1.00×, 4.63 ms) |
| condensed k=10 | 1.00 (4.43 ms) | — | — | — | — | — | — | 1.97 | — | **ffcl** (1.00×, 4.43 ms) |
| hdbscan k=2 ‡ | 1.00 (4.64 ms) | — | — | — | — | — | — | 1.98 † | — | — |
| hdbscan k=5 ‡ | 1.00 (4.74 ms) | — | — | — | — | — | — | 1.82 † | — | — |
| hdbscan k=10 ‡ | 1.00 (4.46 ms) | — | — | — | — | — | — | 1.95 † | — | — |
| kmeans | 1.00 (0.983659 ms) | — | — | — | — | — | — | 1.75 | — | **ffcl** (1.00×, 0.983659 ms) |

## 2-D

### 10000 samples, 1 thread

| workload | ffcl | pico | arborx | pdbscan | wangyiqiu | mlpack | sklearn | clustering | eleobert | winner |
|---|---|---|---|---|---|---|---|---|---|---|
| build | 1.00 (0.745475 ms) | 0.70 | 1.00 | — | — | — | — | — | — | **pico** (0.70×, 0.519738 ms) |
| knn | 1.00 (0.343097 ms) | 0.93 | 0.99 | — | — | — | — | — | — | **pico** (0.93×, 0.320582 ms) |
| radius | 1.00 (1.09 ms) | 0.78 | 1.62 | — | — | — | — | — | — | **pico** (0.78×, 0.842460 ms) |
| dbscan | 1.00 (1.79 ms) | — | 5.09 | 4.12 | — | — | — | 4.40 | 4.53 | **ffcl** (1.00×, 1.79 ms) |
| mst k=2 | 1.00 (16.0 ms) | — | 1.13 | — | 1.34 | — | — | 2.05 | — | **ffcl** (1.00×, 16.0 ms) |
| mst k=5 | 1.00 (16.6 ms) | — | 1.17 | — | 1.81 | — | — | 1.50 | — | **ffcl** (1.00×, 16.6 ms) |
| mst k=10 | 1.00 (15.1 ms) | — | 1.62 | — | 2.79 | — | — | 1.79 | — | **ffcl** (1.00×, 15.1 ms) |
| dendrogram k=2 | 1.00 (16.5 ms) | — | 1.13 | — | 1.33 | — | — | 1.96 | — | **ffcl** (1.00×, 16.5 ms) |
| dendrogram k=5 | 1.00 (17.2 ms) | — | 1.15 | — | 1.78 | — | — | 1.40 | — | **ffcl** (1.00×, 17.2 ms) |
| dendrogram k=10 | 1.00 (15.7 ms) | — | 1.58 | — | 2.72 | — | — | 1.65 | — | **ffcl** (1.00×, 15.7 ms) |
| condensed k=2 | 1.00 (16.2 ms) | — | — | — | — | — | — | 2.06 | — | **ffcl** (1.00×, 16.2 ms) |
| condensed k=5 | 1.00 (17.2 ms) | — | — | — | — | — | — | 1.48 | — | **ffcl** (1.00×, 17.2 ms) |
| condensed k=10 | 1.00 (15.8 ms) | — | — | — | — | — | — | 1.74 | — | **ffcl** (1.00×, 15.8 ms) |
| hdbscan k=2 ‡ | 1.00 (16.3 ms) | — | — | — | — | — | — | 2.07 † | — | — |
| hdbscan k=5 ‡ | 1.00 (17.3 ms) | — | — | — | — | — | — | 1.47 † | — | — |
| hdbscan k=10 ‡ | 1.00 (16.3 ms) | — | — | — | — | — | — | 1.69 † | — | — |
| kmeans | 1.00 (2.91 ms) | — | — | — | — | 9.81 | 3.00 | 0.50 | — | **clustering** (0.50×, 1.45 ms) |

### 10000 samples, 6 threads

| workload | ffcl | pico | arborx | pdbscan | wangyiqiu | mlpack | sklearn | clustering | eleobert | winner |
|---|---|---|---|---|---|---|---|---|---|---|
| build | 1.00 (0.745642 ms) | — | 0.50 | — | — | — | — | — | — | **arborx** (0.50×, 0.371909 ms) |
| knn | 1.00 (0.072732 ms) | — | 1.72 | — | — | — | — | — | — | **ffcl** (1.00×, 0.072732 ms) |
| radius | 1.00 (0.212125 ms) | — | 2.30 | — | — | — | — | — | — | **ffcl** (1.00×, 0.212125 ms) |
| dbscan | 1.00 (1.01 ms) | — | 2.47 | 2.49 | — | — | — | 2.29 | — | **ffcl** (1.00×, 1.01 ms) |
| mst k=2 | 1.00 (5.41 ms) | — | 0.81 | — | 1.37 | — | — | 2.25 | — | **arborx** (0.81×, 4.36 ms) |
| mst k=5 | 1.00 (5.57 ms) | — | 0.78 | — | 1.85 | — | — | 1.74 | — | **arborx** (0.78×, 4.35 ms) |
| mst k=10 | 1.00 (5.44 ms) | — | 1.01 | — | 2.38 | — | — | 1.87 | — | **ffcl** (1.00×, 5.44 ms) |
| dendrogram k=2 | 1.00 (6.12 ms) | — | 0.82 | — | 1.24 | — | — | 2.01 | — | **arborx** (0.82×, 4.99 ms) |
| dendrogram k=5 | 1.00 (6.28 ms) | — | 0.77 | — | 1.69 | — | — | 1.53 | — | **arborx** (0.77×, 4.82 ms) |
| dendrogram k=10 | 1.00 (6.17 ms) | — | 0.92 | — | 2.18 | — | — | 1.64 | — | **arborx** (0.92×, 5.65 ms) |
| condensed k=2 | 1.00 (6.17 ms) | — | — | — | — | — | — | 2.07 | — | **ffcl** (1.00×, 6.17 ms) |
| condensed k=5 | 1.00 (6.40 ms) | — | — | — | — | — | — | 1.60 | — | **ffcl** (1.00×, 6.40 ms) |
| condensed k=10 | 1.00 (6.24 ms) | — | — | — | — | — | — | 1.72 | — | **ffcl** (1.00×, 6.24 ms) |
| hdbscan k=2 ‡ | 1.00 (6.34 ms) | — | — | — | — | — | — | 2.08 † | — | — |
| hdbscan k=5 ‡ | 1.00 (6.35 ms) | — | — | — | — | — | — | 1.67 † | — | — |
| hdbscan k=10 ‡ | 1.00 (6.16 ms) | — | — | — | — | — | — | 1.72 † | — | — |
| kmeans | 1.00 (0.824907 ms) | — | — | — | — | — | — | 2.17 | — | **ffcl** (1.00×, 0.824907 ms) |

## 3-D

### 10000 samples, 1 thread

| workload | ffcl | pico | arborx | pdbscan | wangyiqiu | mlpack | sklearn | clustering | eleobert | winner |
|---|---|---|---|---|---|---|---|---|---|---|
| build | 1.00 (0.807060 ms) | 0.75 | 0.99 | — | — | — | — | — | — | **pico** (0.75×, 0.607096 ms) |
| knn | 1.00 (0.482804 ms) | 0.98 | 1.17 | — | — | — | — | — | — | **pico** (0.98×, 0.471568 ms) |
| radius | 1.00 (0.715372 ms) | 0.80 | 2.09 | — | — | — | — | — | — | **pico** (0.80×, 0.575294 ms) |
| dbscan | 1.00 (5.08 ms) | — | 2.49 | 2.45 | — | — | — | 1.21 | 1.03 | **ffcl** (1.00×, 5.08 ms) |
| mst k=2 | 1.00 (28.2 ms) | — | 1.21 | — | 1.40 | — | — | 1.72 | — | **ffcl** (1.00×, 28.2 ms) |
| mst k=5 | 1.00 (28.8 ms) | — | 1.28 | — | 2.09 | — | — | 1.15 | — | **ffcl** (1.00×, 28.8 ms) |
| mst k=10 | 1.00 (26.0 ms) | — | 1.83 | — | 3.29 | — | — | 1.47 | — | **ffcl** (1.00×, 26.0 ms) |
| dendrogram k=2 | 1.00 (29.0 ms) | — | 1.19 | — | 1.37 | — | — | 1.67 | — | **ffcl** (1.00×, 29.0 ms) |
| dendrogram k=5 | 1.00 (29.3 ms) | — | 1.28 | — | 2.09 | — | — | 1.09 | — | **ffcl** (1.00×, 29.3 ms) |
| dendrogram k=10 | 1.00 (26.6 ms) | — | 1.81 | — | 3.24 | — | — | 1.35 | — | **ffcl** (1.00×, 26.6 ms) |
| condensed k=2 | 1.00 (29.7 ms) | — | — | — | — | — | — | 1.64 | — | **ffcl** (1.00×, 29.7 ms) |
| condensed k=5 | 1.00 (29.7 ms) | — | — | — | — | — | — | 1.13 | — | **ffcl** (1.00×, 29.7 ms) |
| condensed k=10 | 1.00 (26.6 ms) | — | — | — | — | — | — | 1.43 | — | **ffcl** (1.00×, 26.6 ms) |
| hdbscan k=2 ‡ | 1.00 (29.0 ms) | — | — | — | — | — | — | 1.70 † | — | — |
| hdbscan k=5 ‡ | 1.00 (29.7 ms) | — | — | — | — | — | — | 1.13 † | — | — |
| hdbscan k=10 ‡ | 1.00 (26.7 ms) | — | — | — | — | — | — | 1.44 † | — | — |
| kmeans | 1.00 (3.91 ms) | — | — | — | — | 9.32 | 2.47 | 0.48 | — | **clustering** (0.48×, 1.87 ms) |

### 10000 samples, 6 threads

| workload | ffcl | pico | arborx | pdbscan | wangyiqiu | mlpack | sklearn | clustering | eleobert | winner |
|---|---|---|---|---|---|---|---|---|---|---|
| build | 1.00 (0.790140 ms) | — | 0.41 | — | — | — | — | — | — | **arborx** (0.41×, 0.326511 ms) |
| knn | 1.00 (0.129452 ms) | — | 1.30 | — | — | — | — | — | — | **ffcl** (1.00×, 0.129452 ms) |
| radius | 1.00 (0.129958 ms) | — | 2.95 | — | — | — | — | — | — | **ffcl** (1.00×, 0.129958 ms) |
| dbscan | 1.00 (2.94 ms) | — | 1.22 | 1.24 | — | — | — | 0.66 | — | **clustering** (0.66×, 1.94 ms) |
| mst k=2 | 1.00 (7.89 ms) | — | 0.97 | — | 1.57 | — | — | 1.83 | — | **arborx** (0.97×, 7.68 ms) |
| mst k=5 | 1.00 (7.95 ms) | — | 0.96 | — | 2.34 | — | — | 1.33 | — | **arborx** (0.96×, 7.61 ms) |
| mst k=10 | 1.00 (7.59 ms) | — | 1.32 | — | 3.26 | — | — | 1.61 | — | **ffcl** (1.00×, 7.59 ms) |
| dendrogram k=2 | 1.00 (8.98 ms) | — | 0.89 | — | 1.43 | — | — | 1.64 | — | **arborx** (0.89×, 7.95 ms) |
| dendrogram k=5 | 1.00 (8.59 ms) | — | 0.99 | — | 2.22 | — | — | 1.25 | — | **arborx** (0.99×, 8.52 ms) |
| dendrogram k=10 | 1.00 (9.12 ms) | — | 1.14 | — | 2.76 | — | — | 1.32 | — | **ffcl** (1.00×, 9.12 ms) |
| condensed k=2 | 1.00 (8.53 ms) | — | — | — | — | — | — | 1.78 | — | **ffcl** (1.00×, 8.53 ms) |
| condensed k=5 | 1.00 (8.59 ms) | — | — | — | — | — | — | 1.30 | — | **ffcl** (1.00×, 8.59 ms) |
| condensed k=10 | 1.00 (8.68 ms) | — | — | — | — | — | — | 1.47 | — | **ffcl** (1.00×, 8.68 ms) |
| hdbscan k=2 ‡ | 1.00 (8.64 ms) | — | — | — | — | — | — | 1.77 † | — | — |
| hdbscan k=5 ‡ | 1.00 (8.95 ms) | — | — | — | — | — | — | 1.29 † | — | — |
| hdbscan k=10 ‡ | 1.00 (8.23 ms) | — | — | — | — | — | — | 1.57 † | — | — |
| kmeans | 1.00 (1.14 ms) | — | — | — | — | — | — | 2.08 | — | **ffcl** (1.00×, 1.14 ms) |

## 4-D

### 10000 samples, 1 thread

| workload | ffcl | pico | arborx | pdbscan | wangyiqiu | mlpack | sklearn | clustering | eleobert | winner |
|---|---|---|---|---|---|---|---|---|---|---|
| build | 1.00 (0.849186 ms) | 0.74 | 0.97 | — | — | — | — | — | — | **pico** (0.74×, 0.630989 ms) |
| knn | 1.00 (0.784117 ms) | 0.90 | 1.22 | — | — | — | — | — | — | **pico** (0.90×, 0.707088 ms) |
| radius | 1.00 (0.600411 ms) | 0.72 | 1.92 | — | — | — | — | — | — | **pico** (0.72×, 0.431664 ms) |
| dbscan | 1.00 (6.77 ms) | — | 1.61 | 1.76 | — | — | — | 1.03 | — | **ffcl** (1.00×, 6.77 ms) |
| mst k=2 | 1.00 (57.6 ms) | — | 1.03 | — | 1.23 | — | — | 1.04 | — | **ffcl** (1.00×, 57.6 ms) |
| mst k=5 | 1.00 (55.1 ms) | — | 1.19 | — | 1.89 | — | — | 0.72 | — | **clustering** (0.72×, 39.8 ms) |
| mst k=10 | 1.00 (49.6 ms) | — | 1.67 | — | 3.32 | — | — | 0.92 | — | **clustering** (0.92×, 45.6 ms) |
| dendrogram k=2 | 1.00 (58.4 ms) | — | 1.03 | — | 1.23 | — | — | 0.96 | — | **clustering** (0.96×, 56.3 ms) |
| dendrogram k=5 | 1.00 (55.4 ms) | — | 1.20 | — | 1.89 | — | — | 0.67 | — | **clustering** (0.67×, 37.3 ms) |
| dendrogram k=10 | 1.00 (51.0 ms) | — | 1.64 | — | 3.23 | — | — | 0.84 | — | **clustering** (0.84×, 43.0 ms) |
| condensed k=2 | 1.00 (59.4 ms) | — | — | — | — | — | — | 1.02 | — | **ffcl** (1.00×, 59.4 ms) |
| condensed k=5 | 1.00 (56.7 ms) | — | — | — | — | — | — | 0.71 | — | **clustering** (0.71×, 40.4 ms) |
| condensed k=10 | 1.00 (51.1 ms) | — | — | — | — | — | — | 0.90 | — | **clustering** (0.90×, 46.1 ms) |
| hdbscan k=2 ‡ | 1.00 (59.2 ms) | — | — | — | — | — | — | 1.03 † | — | — |
| hdbscan k=5 ‡ | 1.00 (55.9 ms) | — | — | — | — | — | — | 0.72 † | — | — |
| hdbscan k=10 ‡ | 1.00 (49.8 ms) | — | — | — | — | — | — | 0.93 † | — | — |
| kmeans | 1.00 (5.45 ms) | — | — | — | — | 8.17 | 1.89 | 0.61 | — | **clustering** (0.61×, 3.34 ms) |

### 10000 samples, 6 threads

| workload | ffcl | pico | arborx | pdbscan | wangyiqiu | mlpack | sklearn | clustering | eleobert | winner |
|---|---|---|---|---|---|---|---|---|---|---|
| build | 1.00 (0.826672 ms) | — | 0.40 | — | — | — | — | — | — | **arborx** (0.40×, 0.331561 ms) |
| knn | 1.00 (0.155591 ms) | — | 1.61 | — | — | — | — | — | — | **ffcl** (1.00×, 0.155591 ms) |
| radius | 1.00 (0.108417 ms) | — | 2.80 | — | — | — | — | — | — | **ffcl** (1.00×, 0.108417 ms) |
| dbscan | 1.00 (2.92 ms) | — | 1.07 | 1.17 | — | — | — | 0.67 | — | **clustering** (0.67×, 1.97 ms) |
| mst k=2 | 1.00 (13.8 ms) | — | 0.89 | — | 1.49 | — | — | 1.21 | — | **arborx** (0.89×, 12.3 ms) |
| mst k=5 | 1.00 (13.7 ms) | — | 0.98 | — | 2.14 | — | — | 0.88 | — | **clustering** (0.88×, 12.1 ms) |
| mst k=10 | 1.00 (12.5 ms) | — | 1.35 | — | 3.51 | — | — | 1.08 | — | **ffcl** (1.00×, 12.5 ms) |
| dendrogram k=2 | 1.00 (14.2 ms) | — | 0.90 | — | 1.46 | — | — | 1.13 | — | **arborx** (0.90×, 12.9 ms) |
| dendrogram k=5 | 1.00 (14.7 ms) | — | 0.95 | — | 2.00 | — | — | 0.80 | — | **clustering** (0.80×, 11.8 ms) |
| dendrogram k=10 | 1.00 (13.5 ms) | — | 1.32 | — | 3.28 | — | — | 0.97 | — | **clustering** (0.97×, 13.1 ms) |
| condensed k=2 | 1.00 (14.3 ms) | — | — | — | — | — | — | 1.21 | — | **ffcl** (1.00×, 14.3 ms) |
| condensed k=5 | 1.00 (14.7 ms) | — | — | — | — | — | — | 0.86 | — | **clustering** (0.86×, 12.6 ms) |
| condensed k=10 | 1.00 (13.4 ms) | — | — | — | — | — | — | 1.05 | — | **ffcl** (1.00×, 13.4 ms) |
| hdbscan k=2 ‡ | 1.00 (14.5 ms) | — | — | — | — | — | — | 1.24 † | — | — |
| hdbscan k=5 ‡ | 1.00 (14.7 ms) | — | — | — | — | — | — | 0.87 † | — | — |
| hdbscan k=10 ‡ | 1.00 (13.3 ms) | — | — | — | — | — | — | 1.07 † | — | — |
| kmeans | 1.00 (1.25 ms) | — | — | — | — | — | — | 2.08 | — | **ffcl** (1.00×, 1.25 ms) |

## 10-D

### 10000 samples, 1 thread

| workload | ffcl | pico | arborx | pdbscan | wangyiqiu | mlpack | sklearn | clustering | eleobert | winner |
|---|---|---|---|---|---|---|---|---|---|---|
| build | 1.00 (1.08 ms) | 0.97 | 1.12 | — | — | — | — | — | — | **pico** (0.97×, 1.04 ms) |
| knn | 1.00 (14.7 ms) | 0.72 | 1.04 | — | — | — | — | — | — | **pico** (0.72×, 10.7 ms) |
| radius | 1.00 (0.914931 ms) | 0.67 | 1.70 | — | — | — | — | — | — | **pico** (0.67×, 0.612900 ms) |
| dbscan | 1.00 (10.1 ms) | — | — | 1.81 | — | — | — | 1.71 | — | **ffcl** (1.00×, 10.1 ms) |
| mst k=2 | 1.00 (654 ms) | — | 1.32 | — | 4.04 | — | — | 0.33 | — | **clustering** (0.33×, 213 ms) |
| mst k=5 | 1.00 (580 ms) | — | 1.56 | — | — | — | — | 0.23 | — | **clustering** (0.23×, 134 ms) |
| mst k=10 | 1.00 (491 ms) | — | 1.99 | — | — | — | — | 0.31 | — | **clustering** (0.31×, 151 ms) |
| dendrogram k=2 | 1.00 (656 ms) | — | 1.32 | — | 4.06 | — | — | 0.32 | — | **clustering** (0.32×, 208 ms) |
| dendrogram k=5 | 1.00 (580 ms) | — | 1.59 | — | — | — | — | 0.22 | — | **clustering** (0.22×, 130 ms) |
| dendrogram k=10 | 1.00 (492 ms) | — | 1.99 | — | — | — | — | 0.30 | — | **clustering** (0.30×, 147 ms) |
| condensed k=2 | 1.00 (657 ms) | — | — | — | — | — | — | 0.32 | — | **clustering** (0.32×, 213 ms) |
| condensed k=5 | 1.00 (583 ms) | — | — | — | — | — | — | 0.23 | — | **clustering** (0.23×, 134 ms) |
| condensed k=10 | 1.00 (492 ms) | — | — | — | — | — | — | 0.31 | — | **clustering** (0.31×, 152 ms) |
| hdbscan k=2 ‡ | 1.00 (655 ms) | — | — | — | — | — | — | 0.33 † | — | — |
| hdbscan k=5 ‡ | 1.00 (581 ms) | — | — | — | — | — | — | 0.23 † | — | — |
| hdbscan k=10 ‡ | 1.00 (493 ms) | — | — | — | — | — | — | 0.31 † | — | — |
| kmeans | 1.00 (12.1 ms) | — | — | — | — | 6.66 | 1.29 | 0.65 | — | **clustering** (0.65×, 7.90 ms) |

### 10000 samples, 6 threads

| workload | ffcl | pico | arborx | pdbscan | wangyiqiu | mlpack | sklearn | clustering | eleobert | winner |
|---|---|---|---|---|---|---|---|---|---|---|
| build | 1.00 (1.08 ms) | — | 0.38 | — | — | — | — | — | — | **arborx** (0.38×, 0.406054 ms) |
| knn | 1.00 (2.69 ms) | — | 1.14 | — | — | — | — | — | — | **ffcl** (1.00×, 2.69 ms) |
| radius | 1.00 (0.162452 ms) | — | 2.27 | — | — | — | — | — | — | **ffcl** (1.00×, 0.162452 ms) |
| dbscan | 1.00 (4.18 ms) | — | — | 1.12 | — | — | — | 1.05 | — | **ffcl** (1.00×, 4.18 ms) |
| mst k=2 | 1.00 (141 ms) | — | 1.24 | — | 4.44 | — | — | 0.36 | — | **clustering** (0.36×, 50.7 ms) |
| mst k=5 | 1.00 (125 ms) | — | 1.44 | — | — | — | — | 0.24 | — | **clustering** (0.24×, 30.6 ms) |
| mst k=10 | 1.00 (105 ms) | — | 1.84 | — | — | — | — | 0.32 | — | **clustering** (0.32×, 33.0 ms) |
| dendrogram k=2 | 1.00 (142 ms) | — | 1.23 | — | 4.41 | — | — | 0.35 | — | **clustering** (0.35×, 49.8 ms) |
| dendrogram k=5 | 1.00 (126 ms) | — | 1.46 | — | — | — | — | 0.23 | — | **clustering** (0.23×, 29.5 ms) |
| dendrogram k=10 | 1.00 (105 ms) | — | 1.84 | — | — | — | — | 0.31 | — | **clustering** (0.31×, 32.6 ms) |
| condensed k=2 | 1.00 (144 ms) | — | — | — | — | — | — | 0.36 | — | **clustering** (0.36×, 51.6 ms) |
| condensed k=5 | 1.00 (126 ms) | — | — | — | — | — | — | 0.24 | — | **clustering** (0.24×, 30.7 ms) |
| condensed k=10 | 1.00 (106 ms) | — | — | — | — | — | — | 0.32 | — | **clustering** (0.32×, 33.7 ms) |
| hdbscan k=2 ‡ | 1.00 (142 ms) | — | — | — | — | — | — | 0.36 † | — | — |
| hdbscan k=5 ‡ | 1.00 (126 ms) | — | — | — | — | — | — | 0.24 † | — | — |
| hdbscan k=10 ‡ | 1.00 (105 ms) | — | — | — | — | — | — | 0.32 † | — | — |
| kmeans | 1.00 (2.73 ms) | — | — | — | — | — | — | 1.47 | — | **ffcl** (1.00×, 2.73 ms) |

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
| 1 | mst_single k=2 ‡ | 1.00 (37.3 ms) | — | — | — | — | — | — | — | — | — |
| 1 | kmedoids ‡ | 1.00 (222 ms) | — | — | — | — | — | — | — | — | — |
| 2 | mst_single k=2 ‡ | 1.00 (18.9 ms) | — | — | — | — | — | — | — | — | — |
| 2 | kmedoids ‡ | 1.00 (209 ms) | — | — | — | — | — | — | — | — | — |
| 3 | mst_single k=2 ‡ | 1.00 (33.2 ms) | — | — | — | — | — | — | — | — | — |
| 3 | kmedoids ‡ | 1.00 (192 ms) | — | — | — | — | — | — | — | — | — |
| 4 | mst_single k=2 ‡ | 1.00 (60.8 ms) | — | — | — | — | — | — | — | — | — |
| 4 | kmedoids ‡ | 1.00 (177 ms) | — | — | — | — | — | — | — | — | — |
| 10 | mst_single k=2 ‡ | 1.00 (281 ms) | — | — | — | — | — | — | — | — | — |
| 10 | kmedoids ‡ | 1.00 (202 ms) | — | — | — | — | — | — | — | — | — |

### 6 threads

| dim | workload | ffcl | pico | arborx | pdbscan | wangyiqiu | mlpack | sklearn | clustering | eleobert | winner |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | mst_single k=2 ‡ | 1.00 (37.2 ms) | — | — | — | — | — | — | — | — | — |
| 1 | kmedoids ‡ | 1.00 (78.6 ms) | — | — | — | — | — | — | — | — | — |
| 2 | mst_single k=2 ‡ | 1.00 (18.1 ms) | — | — | — | — | — | — | — | — | — |
| 2 | kmedoids ‡ | 1.00 (71.0 ms) | — | — | — | — | — | — | — | — | — |
| 3 | mst_single k=2 ‡ | 1.00 (31.7 ms) | — | — | — | — | — | — | — | — | — |
| 3 | kmedoids ‡ | 1.00 (69.9 ms) | — | — | — | — | — | — | — | — | — |
| 4 | mst_single k=2 ‡ | 1.00 (58.5 ms) | — | — | — | — | — | — | — | — | — |
| 4 | kmedoids ‡ | 1.00 (69.9 ms) | — | — | — | — | — | — | — | — | — |
| 10 | mst_single k=2 ‡ | 1.00 (239 ms) | — | — | — | — | — | — | — | — | — |
| 10 | kmedoids ‡ | 1.00 (67.1 ms) | — | — | — | — | — | — | — | — | — |

## Findings

FFCL is fastest in **67 of 140** comparable cells, median rank **2**, median **1.33×** off the best measured library.

The other **50** rows (‡) have no complete reference cell, so FFCL is the only entrant and the winner column is a dash rather than `ffcl`. They are excluded from the ranks below, which compare measured libraries only.

| workload | FFCL median rank | fastest measured reference |
|---|---|---|
| build | 2 | arborx (5/10) |
| knn | 2 | pico (5/10) |
| radius | 2 | pico (5/10) |
| dbscan | 1 | clustering (6/10) |
| mst | 2 | arborx (18/30) |
| dendrogram | 2 | arborx (17/30) |
| condensed | 1 | clustering (30/30) |
| kmeans | 2 | clustering (10/10) |

### By workload

| workload | against | mean ratio (library ÷ FFCL) | cells |
|---|---|---|---|
| build | pico | 0.77× | 5 |
| build | arborx | 0.65× | 10 |
| knn | pico | 0.87× | 5 |
| knn | arborx | 1.24× | 10 |
| radius | pico | 0.68× | 5 |
| radius | arborx | 1.92× | 10 |
| dbscan | arborx | 2.29× | 8 |
| dbscan | pdbscan | 1.84× | 8 |
| dbscan | eleobert | 2.16× | 2 |
| dbscan | clustering | 2.22× | 10 |
| mst | arborx | 1.16× | 30 |
| mst | wangyiqiu | 2.20× | 20 |
| mst | clustering | 1.11× | 30 |
| dendrogram | arborx | 1.16× | 30 |
| dendrogram | wangyiqiu | 2.11× | 20 |
| dendrogram | clustering | 1.03× | 30 |
| condensed | clustering | 1.08× | 30 |
| kmeans | mlpack | 9.05× | 5 |
| kmeans | sklearn | 2.15× | 5 |
| kmeans | clustering | 1.00× | 10 |

A ratio below 1 means FFCL is faster than that library on those rows, above 1 slower — the same direction as the tables.

Cells where a measured reference is more than 1.5× faster than FFCL (ratio < 0.67):

| library | row | samples | features | threads | ratio |
|---|---|---|---|---|---|
| clustering | dendrogram k=5 | 10000 | 10 | 1 | 0.22 |
| clustering | condensed k=5 | 10000 | 10 | 1 | 0.23 |
| clustering | mst k=5 | 10000 | 10 | 1 | 0.23 |
| clustering | dendrogram k=5 | 10000 | 10 | 6 | 0.23 |
| clustering | condensed k=5 | 10000 | 10 | 6 | 0.24 |
| clustering | mst k=5 | 10000 | 10 | 6 | 0.24 |
| clustering | dendrogram k=10 | 10000 | 10 | 1 | 0.30 |
| clustering | mst k=10 | 10000 | 10 | 1 | 0.31 |
| clustering | condensed k=10 | 10000 | 10 | 1 | 0.31 |
| clustering | dendrogram k=10 | 10000 | 10 | 6 | 0.31 |
| clustering | mst k=10 | 10000 | 10 | 6 | 0.32 |
| clustering | dendrogram k=2 | 10000 | 10 | 1 | 0.32 |
| clustering | condensed k=10 | 10000 | 10 | 6 | 0.32 |
| clustering | condensed k=2 | 10000 | 10 | 1 | 0.32 |
| clustering | mst k=2 | 10000 | 10 | 1 | 0.33 |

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

