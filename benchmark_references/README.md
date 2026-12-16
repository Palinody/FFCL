# FFCL against the reference libraries

FFCL against the reference libraries under `benchmark_references/`, at 10 000 samples, five feature counts, one and six threads. Every table is a pure function of the cell files; nothing is hand-edited.

## How to read this

- **CPU** Intel(R) Core(TM) i9-9900KF CPU @ 3.60GHz, 8 physical cores, 16 hardware threads (SMT on), governor `performance`.
- **Compiler** g++-16 (Ubuntu 16-20260322-1ubuntu1.1) 16.0.1 20260322 (experimental) [trunk r16-8246-g569ace1fa50] for FFCL; the reference adapters build at `-O3 -march=native`.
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
| build | 1.00 (0.544919 ms) | 0.71 | 0.95 | — | — | — | — | — | — | **pico** (0.71×, 0.386066 ms) |
| knn | 1.00 (0.260553 ms) | 0.88 | 0.83 | — | — | — | — | — | — | **arborx** (0.83×, 0.216947 ms) |
| radius | 1.00 (3.96 ms) | 0.76 | 1.85 | — | — | — | — | — | — | **pico** (0.76×, 3.01 ms) |
| dbscan | 1.00 (0.356773 ms) | — | 3.54 | — | — | — | — | 24.91 | — | **ffcl** (1.00×, 0.356773 ms) |
| mst k=2 | 1.00 (8.21 ms) | — | 1.15 | — | — | — | — | 2.42 | — | **ffcl** (1.00×, 8.21 ms) |
| mst k=5 | 1.00 (8.82 ms) | — | 1.09 | — | — | — | — | 2.07 | — | **ffcl** (1.00×, 8.82 ms) |
| mst k=10 | 1.00 (8.25 ms) | — | 1.39 | — | — | — | — | 2.25 | — | **ffcl** (1.00×, 8.25 ms) |
| dendrogram k=2 | 1.00 (8.77 ms) | — | 1.13 | — | — | — | — | 2.28 | — | **ffcl** (1.00×, 8.77 ms) |
| dendrogram k=5 | 1.00 (9.58 ms) | — | 1.06 | — | — | — | — | 1.91 | — | **ffcl** (1.00×, 9.58 ms) |
| dendrogram k=10 | 1.00 (8.91 ms) | — | 1.34 | — | — | — | — | 2.10 | — | **ffcl** (1.00×, 8.91 ms) |
| condensed k=2 | 1.00 (8.78 ms) | — | — | — | — | — | — | 2.32 | — | **ffcl** (1.00×, 8.78 ms) |
| condensed k=5 | 1.00 (9.57 ms) | — | — | — | — | — | — | 1.96 | — | **ffcl** (1.00×, 9.57 ms) |
| condensed k=10 | 1.00 (8.92 ms) | — | — | — | — | — | — | 2.13 | — | **ffcl** (1.00×, 8.92 ms) |
| hdbscan k=2 ‡ | 1.00 (9.06 ms) | — | — | — | — | — | — | 2.25 † | — | — |
| hdbscan k=5 ‡ | 1.00 (9.87 ms) | — | — | — | — | — | — | 1.92 † | — | — |
| hdbscan k=10 ‡ | 1.00 (9.20 ms) | — | — | — | — | — | — | 2.07 † | — | — |
| kmeans | 1.00 (2.64 ms) | — | — | — | — | 9.29 | 3.85 | 0.37 | — | **clustering** (0.37×, 0.980138 ms) |

### 10000 samples, 6 threads

| workload | ffcl | pico | arborx | pdbscan | wangyiqiu | mlpack | sklearn | clustering | eleobert | winner |
|---|---|---|---|---|---|---|---|---|---|---|
| build | 1.00 (0.511686 ms) | — | 0.46 | — | — | — | — | — | — | **arborx** (0.46×, 0.234541 ms) |
| knn | 1.00 (0.056623 ms) | — | 1.63 | — | — | — | — | — | — | **ffcl** (1.00×, 0.056623 ms) |
| radius | 1.00 (0.699960 ms) | — | 2.34 | — | — | — | — | — | — | **ffcl** (1.00×, 0.699960 ms) |
| dbscan | 1.00 (0.398243 ms) | — | 2.14 | — | — | — | — | 7.14 | — | **ffcl** (1.00×, 0.398243 ms) |
| mst k=2 | 1.00 (3.57 ms) | — | 0.62 | — | — | — | — | 2.42 | — | **arborx** (0.62×, 2.19 ms) |
| mst k=5 | 1.00 (3.83 ms) | — | 0.58 | — | — | — | — | 2.11 | — | **arborx** (0.58×, 2.23 ms) |
| mst k=10 | 1.00 (3.42 ms) | — | 0.75 | — | — | — | — | 2.48 | — | **arborx** (0.75×, 2.55 ms) |
| dendrogram k=2 | 1.00 (4.33 ms) | — | 0.64 | — | — | — | — | 2.01 | — | **arborx** (0.64×, 2.78 ms) |
| dendrogram k=5 | 1.00 (4.26 ms) | — | 0.66 | — | — | — | — | 1.92 | — | **arborx** (0.66×, 2.81 ms) |
| dendrogram k=10 | 1.00 (4.01 ms) | — | 0.76 | — | — | — | — | 2.16 | — | **arborx** (0.76×, 3.06 ms) |
| condensed k=2 | 1.00 (4.24 ms) | — | — | — | — | — | — | 2.14 | — | **ffcl** (1.00×, 4.24 ms) |
| condensed k=5 | 1.00 (4.51 ms) | — | — | — | — | — | — | 1.88 | — | **ffcl** (1.00×, 4.51 ms) |
| condensed k=10 | 1.00 (4.20 ms) | — | — | — | — | — | — | 2.06 | — | **ffcl** (1.00×, 4.20 ms) |
| hdbscan k=2 ‡ | 1.00 (4.49 ms) | — | — | — | — | — | — | 2.01 † | — | — |
| hdbscan k=5 ‡ | 1.00 (4.76 ms) | — | — | — | — | — | — | 1.82 † | — | — |
| hdbscan k=10 ‡ | 1.00 (4.41 ms) | — | — | — | — | — | — | 1.99 † | — | — |
| kmeans | 1.00 (0.715305 ms) | — | — | — | — | — | — | 2.01 | — | **ffcl** (1.00×, 0.715305 ms) |

## 2-D

### 10000 samples, 1 thread

| workload | ffcl | pico | arborx | pdbscan | wangyiqiu | mlpack | sklearn | clustering | eleobert | winner |
|---|---|---|---|---|---|---|---|---|---|---|
| build | 1.00 (0.611052 ms) | 0.80 | 1.40 | — | — | — | — | — | — | **pico** (0.80×, 0.486651 ms) |
| knn | 1.00 (0.344085 ms) | 0.83 | 1.36 | — | — | — | — | — | — | **pico** (0.83×, 0.285003 ms) |
| radius | 1.00 (1.07 ms) | 0.70 | 1.55 | — | — | — | — | — | — | **pico** (0.70×, 0.746995 ms) |
| dbscan | 1.00 (1.78 ms) | — | 4.92 | 3.96 | — | — | — | 4.08 | 4.02 | **ffcl** (1.00×, 1.78 ms) |
| mst k=2 | 1.00 (15.1 ms) | — | 1.16 | — | 1.28 | — | — | 2.00 | — | **ffcl** (1.00×, 15.1 ms) |
| mst k=5 | 1.00 (15.7 ms) | — | 1.18 | — | 1.75 | — | — | 1.44 | — | **ffcl** (1.00×, 15.7 ms) |
| mst k=10 | 1.00 (14.5 ms) | — | 1.63 | — | 2.66 | — | — | 1.71 | — | **ffcl** (1.00×, 14.5 ms) |
| dendrogram k=2 | 1.00 (15.9 ms) | — | 1.13 | — | 1.24 | — | — | 1.91 | — | **ffcl** (1.00×, 15.9 ms) |
| dendrogram k=5 | 1.00 (16.7 ms) | — | 1.14 | — | 1.68 | — | — | 1.37 | — | **ffcl** (1.00×, 16.7 ms) |
| dendrogram k=10 | 1.00 (15.5 ms) | — | 1.57 | — | 2.56 | — | — | 1.62 | — | **ffcl** (1.00×, 15.5 ms) |
| condensed k=2 | 1.00 (16.3 ms) | — | — | — | — | — | — | 1.87 | — | **ffcl** (1.00×, 16.3 ms) |
| condensed k=5 | 1.00 (16.7 ms) | — | — | — | — | — | — | 1.38 | — | **ffcl** (1.00×, 16.7 ms) |
| condensed k=10 | 1.00 (15.5 ms) | — | — | — | — | — | — | 1.63 | — | **ffcl** (1.00×, 15.5 ms) |
| hdbscan k=2 ‡ | 1.00 (16.2 ms) | — | — | — | — | — | — | 1.91 † | — | — |
| hdbscan k=5 ‡ | 1.00 (17.0 ms) | — | — | — | — | — | — | 1.37 † | — | — |
| hdbscan k=10 ‡ | 1.00 (15.8 ms) | — | — | — | — | — | — | 1.61 † | — | — |
| kmeans | 1.00 (3.56 ms) | — | — | — | — | 6.59 | 2.08 | 0.36 | — | **clustering** (0.36×, 1.27 ms) |

### 10000 samples, 6 threads

| workload | ffcl | pico | arborx | pdbscan | wangyiqiu | mlpack | sklearn | clustering | eleobert | winner |
|---|---|---|---|---|---|---|---|---|---|---|
| build | 1.00 (0.577496 ms) | — | 0.49 | — | — | — | — | — | — | **arborx** (0.49×, 0.282088 ms) |
| knn | 1.00 (0.071621 ms) | — | 1.56 | — | — | — | — | — | — | **ffcl** (1.00×, 0.071621 ms) |
| radius | 1.00 (0.186882 ms) | — | 2.22 | — | — | — | — | — | — | **ffcl** (1.00×, 0.186882 ms) |
| dbscan | 1.00 (0.921345 ms) | — | 2.48 | 2.74 | — | — | — | 2.27 | — | **ffcl** (1.00×, 0.921345 ms) |
| mst k=2 | 1.00 (4.86 ms) | — | 0.76 | — | 1.34 | — | — | 2.05 | — | **arborx** (0.76×, 3.70 ms) |
| mst k=5 | 1.00 (4.99 ms) | — | 0.78 | — | 1.81 | — | — | 1.80 | — | **arborx** (0.78×, 3.88 ms) |
| mst k=10 | 1.00 (4.68 ms) | — | 1.02 | — | 2.46 | — | — | 1.93 | — | **ffcl** (1.00×, 4.68 ms) |
| dendrogram k=2 | 1.00 (5.50 ms) | — | 0.75 | — | 1.25 | — | — | 2.04 | — | **arborx** (0.75×, 4.14 ms) |
| dendrogram k=5 | 1.00 (5.53 ms) | — | 0.78 | — | 1.69 | — | — | 1.69 | — | **arborx** (0.78×, 4.30 ms) |
| dendrogram k=10 | 1.00 (5.28 ms) | — | 0.97 | — | 2.25 | — | — | 1.74 | — | **arborx** (0.97×, 5.13 ms) |
| condensed k=2 | 1.00 (5.52 ms) | — | — | — | — | — | — | 1.90 | — | **ffcl** (1.00×, 5.52 ms) |
| condensed k=5 | 1.00 (5.75 ms) | — | — | — | — | — | — | 1.65 | — | **ffcl** (1.00×, 5.75 ms) |
| condensed k=10 | 1.00 (5.37 ms) | — | — | — | — | — | — | 1.76 | — | **ffcl** (1.00×, 5.37 ms) |
| hdbscan k=2 ‡ | 1.00 (5.95 ms) | — | — | — | — | — | — | 1.90 † | — | — |
| hdbscan k=5 ‡ | 1.00 (5.98 ms) | — | — | — | — | — | — | 1.63 † | — | — |
| hdbscan k=10 ‡ | 1.00 (5.56 ms) | — | — | — | — | — | — | 1.83 † | — | — |
| kmeans | 1.00 (0.909095 ms) | — | — | — | — | — | — | 1.14 | — | **ffcl** (1.00×, 0.909095 ms) |

## 3-D

### 10000 samples, 1 thread

| workload | ffcl | pico | arborx | pdbscan | wangyiqiu | mlpack | sklearn | clustering | eleobert | winner |
|---|---|---|---|---|---|---|---|---|---|---|
| build | 1.00 (0.648885 ms) | 0.88 | 1.10 | — | — | — | — | — | — | **pico** (0.88×, 0.570052 ms) |
| knn | 1.00 (0.566031 ms) | 0.78 | 0.95 | — | — | — | — | — | — | **pico** (0.78×, 0.441858 ms) |
| radius | 1.00 (0.792224 ms) | 0.69 | 1.75 | — | — | — | — | — | — | **pico** (0.69×, 0.543910 ms) |
| dbscan | 1.00 (4.50 ms) | — | 2.67 | 2.62 | — | — | — | 1.29 | 1.08 | **ffcl** (1.00×, 4.50 ms) |
| mst k=2 | 1.00 (30.5 ms) | — | 1.06 | — | 1.16 | — | — | 1.50 | — | **ffcl** (1.00×, 30.5 ms) |
| mst k=5 | 1.00 (29.4 ms) | — | 1.18 | — | 1.88 | — | — | 1.05 | — | **ffcl** (1.00×, 29.4 ms) |
| mst k=10 | 1.00 (27.1 ms) | — | 1.66 | — | 2.89 | — | — | 1.30 | — | **ffcl** (1.00×, 27.1 ms) |
| dendrogram k=2 | 1.00 (31.6 ms) | — | 1.03 | — | 1.39 | — | — | 1.46 | — | **ffcl** (1.00×, 31.6 ms) |
| dendrogram k=5 | 1.00 (30.3 ms) | — | 1.16 | — | 1.85 | — | — | 1.02 | — | **ffcl** (1.00×, 30.3 ms) |
| dendrogram k=10 | 1.00 (27.9 ms) | — | 1.63 | — | 2.86 | — | — | 1.27 | — | **ffcl** (1.00×, 27.9 ms) |
| condensed k=2 | 1.00 (31.5 ms) | — | — | — | — | — | — | 1.47 | — | **ffcl** (1.00×, 31.5 ms) |
| condensed k=5 | 1.00 (30.3 ms) | — | — | — | — | — | — | 1.03 | — | **ffcl** (1.00×, 30.3 ms) |
| condensed k=10 | 1.00 (28.0 ms) | — | — | — | — | — | — | 1.27 | — | **ffcl** (1.00×, 28.0 ms) |
| hdbscan k=2 ‡ | 1.00 (31.9 ms) | — | — | — | — | — | — | 1.46 † | — | — |
| hdbscan k=5 ‡ | 1.00 (31.4 ms) | — | — | — | — | — | — | 1.44 † | — | — |
| hdbscan k=10 ‡ | 1.00 (28.3 ms) | — | — | — | — | — | — | 1.26 † | — | — |
| kmeans | 1.00 (5.59 ms) | — | — | — | — | 5.41 | 2.53 | 0.29 | — | **clustering** (0.29×, 1.65 ms) |

### 10000 samples, 6 threads

| workload | ffcl | pico | arborx | pdbscan | wangyiqiu | mlpack | sklearn | clustering | eleobert | winner |
|---|---|---|---|---|---|---|---|---|---|---|
| build | 1.00 (0.617318 ms) | — | 0.47 | — | — | — | — | — | — | **arborx** (0.47×, 0.289588 ms) |
| knn | 1.00 (0.111067 ms) | — | 1.38 | — | — | — | — | — | — | **ffcl** (1.00×, 0.111067 ms) |
| radius | 1.00 (0.140240 ms) | — | 2.45 | — | — | — | — | — | — | **ffcl** (1.00×, 0.140240 ms) |
| dbscan | 1.00 (2.49 ms) | — | 1.31 | 1.45 | — | — | — | 0.71 | — | **clustering** (0.71×, 1.76 ms) |
| mst k=2 | 1.00 (7.84 ms) | — | 0.82 | — | 1.38 | — | — | 1.70 | — | **arborx** (0.82×, 6.40 ms) |
| mst k=5 | 1.00 (7.60 ms) | — | 0.90 | — | 2.15 | — | — | 1.32 | — | **arborx** (0.90×, 6.87 ms) |
| mst k=10 | 1.00 (7.21 ms) | — | 1.21 | — | 3.03 | — | — | 1.52 | — | **ffcl** (1.00×, 7.21 ms) |
| dendrogram k=2 | 1.00 (8.50 ms) | — | 0.80 | — | 1.31 | — | — | 1.59 | — | **arborx** (0.80×, 6.84 ms) |
| dendrogram k=5 | 1.00 (8.14 ms) | — | 0.90 | — | 2.05 | — | — | 1.28 | — | **arborx** (0.90×, 7.30 ms) |
| dendrogram k=10 | 1.00 (7.85 ms) | — | 1.16 | — | 2.82 | — | — | 1.42 | — | **ffcl** (1.00×, 7.85 ms) |
| condensed k=2 | 1.00 (8.46 ms) | — | — | — | — | — | — | 1.63 | — | **ffcl** (1.00×, 8.46 ms) |
| condensed k=5 | 1.00 (8.27 ms) | — | — | — | — | — | — | 1.25 | — | **ffcl** (1.00×, 8.27 ms) |
| condensed k=10 | 1.00 (7.83 ms) | — | — | — | — | — | — | 1.52 | — | **ffcl** (1.00×, 7.83 ms) |
| hdbscan k=2 ‡ | 1.00 (8.71 ms) | — | — | — | — | — | — | 1.62 † | — | — |
| hdbscan k=5 ‡ | 1.00 (8.54 ms) | — | — | — | — | — | — | 1.25 † | — | — |
| hdbscan k=10 ‡ | 1.00 (7.97 ms) | — | — | — | — | — | — | 1.46 † | — | — |
| kmeans | 1.00 (1.17 ms) | — | — | — | — | — | — | 1.54 | — | **ffcl** (1.00×, 1.17 ms) |

## 4-D

### 10000 samples, 1 thread

| workload | ffcl | pico | arborx | pdbscan | wangyiqiu | mlpack | sklearn | clustering | eleobert | winner |
|---|---|---|---|---|---|---|---|---|---|---|
| build | 1.00 (0.688816 ms) | 0.85 | 1.15 | — | — | — | — | — | — | **pico** (0.85×, 0.587732 ms) |
| knn | 1.00 (0.916797 ms) | 0.76 | 1.04 | — | — | — | — | — | — | **pico** (0.76×, 0.692669 ms) |
| radius | 1.00 (0.659442 ms) | 0.60 | 1.59 | — | — | — | — | — | — | **pico** (0.60×, 0.397089 ms) |
| dbscan | 1.00 (6.78 ms) | — | 1.51 | 1.60 | — | — | — | 0.95 | — | **clustering** (0.95×, 6.42 ms) |
| mst k=2 | 1.00 (55.8 ms) | — | 1.01 | — | 1.08 | — | — | 0.98 | — | **clustering** (0.98×, 54.9 ms) |
| mst k=5 | 1.00 (52.3 ms) | — | 1.19 | — | 1.72 | — | — | 0.69 | — | **clustering** (0.69×, 36.0 ms) |
| mst k=10 | 1.00 (48.0 ms) | — | 1.64 | — | 2.96 | — | — | 0.87 | — | **clustering** (0.87×, 41.8 ms) |
| dendrogram k=2 | 1.00 (56.5 ms) | — | 1.01 | — | 1.08 | — | — | 0.98 | — | **clustering** (0.98×, 55.1 ms) |
| dendrogram k=5 | 1.00 (52.7 ms) | — | 1.19 | — | 1.72 | — | — | 0.69 | — | **clustering** (0.69×, 36.1 ms) |
| dendrogram k=10 | 1.00 (48.9 ms) | — | 1.62 | — | 2.93 | — | — | 0.86 | — | **clustering** (0.86×, 41.9 ms) |
| condensed k=2 | 1.00 (55.9 ms) | — | — | — | — | — | — | 0.99 | — | **clustering** (0.99×, 55.2 ms) |
| condensed k=5 | 1.00 (52.7 ms) | — | — | — | — | — | — | 0.69 | — | **clustering** (0.69×, 36.5 ms) |
| condensed k=10 | 1.00 (49.0 ms) | — | — | — | — | — | — | 0.86 | — | **clustering** (0.86×, 42.1 ms) |
| hdbscan k=2 ‡ | 1.00 (56.3 ms) | — | — | — | — | — | — | 0.99 † | — | — |
| hdbscan k=5 ‡ | 1.00 (53.1 ms) | — | — | — | — | — | — | 0.69 † | — | — |
| hdbscan k=10 ‡ | 1.00 (49.0 ms) | — | — | — | — | — | — | 0.86 † | — | — |
| kmeans | 1.00 (7.77 ms) | — | — | — | — | 4.70 | 2.15 | 0.35 | — | **clustering** (0.35×, 2.70 ms) |

### 10000 samples, 6 threads

| workload | ffcl | pico | arborx | pdbscan | wangyiqiu | mlpack | sklearn | clustering | eleobert | winner |
|---|---|---|---|---|---|---|---|---|---|---|
| build | 1.00 (0.654094 ms) | — | 0.48 | — | — | — | — | — | — | **arborx** (0.48×, 0.315673 ms) |
| knn | 1.00 (0.174450 ms) | — | 1.32 | — | — | — | — | — | — | **ffcl** (1.00×, 0.174450 ms) |
| radius | 1.00 (0.115771 ms) | — | 2.25 | — | — | — | — | — | — | **ffcl** (1.00×, 0.115771 ms) |
| dbscan | 1.00 (2.50 ms) | — | 1.16 | 1.32 | — | — | — | 0.73 | — | **clustering** (0.73×, 1.83 ms) |
| mst k=2 | 1.00 (12.6 ms) | — | 0.88 | — | 1.34 | — | — | 1.12 | — | **arborx** (0.88×, 11.0 ms) |
| mst k=5 | 1.00 (12.0 ms) | — | 1.00 | — | 2.03 | — | — | 0.87 | — | **clustering** (0.87×, 10.4 ms) |
| mst k=10 | 1.00 (10.9 ms) | — | 1.38 | — | 3.32 | — | — | 1.10 | — | **ffcl** (1.00×, 10.9 ms) |
| dendrogram k=2 | 1.00 (13.3 ms) | — | 0.86 | — | 1.31 | — | — | 1.09 | — | **arborx** (0.86×, 11.4 ms) |
| dendrogram k=5 | 1.00 (12.7 ms) | — | 0.98 | — | 1.94 | — | — | 0.84 | — | **clustering** (0.84×, 10.6 ms) |
| dendrogram k=10 | 1.00 (11.5 ms) | — | 1.34 | — | 3.21 | — | — | 1.06 | — | **ffcl** (1.00×, 11.5 ms) |
| condensed k=2 | 1.00 (13.2 ms) | — | — | — | — | — | — | 1.09 | — | **ffcl** (1.00×, 13.2 ms) |
| condensed k=5 | 1.00 (12.7 ms) | — | — | — | — | — | — | 0.85 | — | **clustering** (0.85×, 10.8 ms) |
| condensed k=10 | 1.00 (11.5 ms) | — | — | — | — | — | — | 1.07 | — | **ffcl** (1.00×, 11.5 ms) |
| hdbscan k=2 ‡ | 1.00 (13.5 ms) | — | — | — | — | — | — | 1.10 † | — | — |
| hdbscan k=5 ‡ | 1.00 (12.9 ms) | — | — | — | — | — | — | 0.85 † | — | — |
| hdbscan k=10 ‡ | 1.00 (11.7 ms) | — | — | — | — | — | — | 1.06 † | — | — |
| kmeans | 1.00 (1.49 ms) | — | — | — | — | — | — | 1.08 | — | **ffcl** (1.00×, 1.49 ms) |

## 10-D

### 10000 samples, 1 thread

| workload | ffcl | pico | arborx | pdbscan | wangyiqiu | mlpack | sklearn | clustering | eleobert | winner |
|---|---|---|---|---|---|---|---|---|---|---|
| build | 1.00 (0.878515 ms) | 1.12 | 1.24 | — | — | — | — | — | — | **ffcl** (1.00×, 0.878515 ms) |
| knn | 1.00 (14.2 ms) | 0.74 | 1.00 | — | — | — | — | — | — | **pico** (0.74×, 10.6 ms) |
| radius | 1.00 (0.885107 ms) | 0.68 | 1.78 | — | — | — | — | — | — | **pico** (0.68×, 0.602838 ms) |
| dbscan | 1.00 (9.58 ms) | — | — | 1.64 | — | — | — | 1.54 | — | **ffcl** (1.00×, 9.58 ms) |
| mst k=2 | 1.00 (516 ms) | — | 1.60 | — | 3.84 | — | — | 0.40 | — | **clustering** (0.40×, 207 ms) |
| mst k=5 | 1.00 (466 ms) | — | 1.86 | — | — | — | — | 0.29 | — | **clustering** (0.29×, 134 ms) |
| mst k=10 | 1.00 (414 ms) | — | 2.39 | — | — | — | — | 0.35 | — | **clustering** (0.35×, 144 ms) |
| dendrogram k=2 | 1.00 (513 ms) | — | 1.63 | — | 3.77 | — | — | 0.38 | — | **clustering** (0.38×, 194 ms) |
| dendrogram k=5 | 1.00 (461 ms) | — | 2.32 | — | — | — | — | 0.28 | — | **clustering** (0.28×, 129 ms) |
| dendrogram k=10 | 1.00 (413 ms) | — | 2.75 | — | — | — | — | 0.35 | — | **clustering** (0.35×, 145 ms) |
| condensed k=2 | 1.00 (515 ms) | — | — | — | — | — | — | 0.39 | — | **clustering** (0.39×, 199 ms) |
| condensed k=5 | 1.00 (467 ms) | — | — | — | — | — | — | 0.26 | — | **clustering** (0.26×, 120 ms) |
| condensed k=10 | 1.00 (419 ms) | — | — | — | — | — | — | 0.33 | — | **clustering** (0.33×, 136 ms) |
| hdbscan k=2 ‡ | 1.00 (515 ms) | — | — | — | — | — | — | 0.40 † | — | — |
| hdbscan k=5 ‡ | 1.00 (464 ms) | — | — | — | — | — | — | 0.34 † | — | — |
| hdbscan k=10 ‡ | 1.00 (412 ms) | — | — | — | — | — | — | 0.35 † | — | — |
| kmeans | 1.00 (12.9 ms) | — | — | — | — | 5.58 | 1.04 | 0.59 | — | **clustering** (0.59×, 7.55 ms) |

### 10000 samples, 6 threads

| workload | ffcl | pico | arborx | pdbscan | wangyiqiu | mlpack | sklearn | clustering | eleobert | winner |
|---|---|---|---|---|---|---|---|---|---|---|
| build | 1.00 (0.864045 ms) | — | 0.43 | — | — | — | — | — | — | **arborx** (0.43×, 0.372659 ms) |
| knn | 1.00 (2.53 ms) | — | 1.07 | — | — | — | — | — | — | **ffcl** (1.00×, 2.53 ms) |
| radius | 1.00 (0.154933 ms) | — | 2.33 | — | — | — | — | — | — | **ffcl** (1.00×, 0.154933 ms) |
| dbscan | 1.00 (3.55 ms) | — | — | 1.17 | — | — | — | 1.10 | — | **ffcl** (1.00×, 3.55 ms) |
| mst k=2 | 1.00 (106 ms) | — | 1.51 | — | 4.21 | — | — | 0.45 | — | **clustering** (0.45×, 47.5 ms) |
| mst k=5 | 1.00 (93.5 ms) | — | 1.76 | — | — | — | — | 0.30 | — | **clustering** (0.30×, 28.3 ms) |
| mst k=10 | 1.00 (81.7 ms) | — | 2.17 | — | — | — | — | 0.38 | — | **clustering** (0.38×, 31.4 ms) |
| dendrogram k=2 | 1.00 (107 ms) | — | 1.50 | — | 4.16 | — | — | 0.45 | — | **clustering** (0.45×, 47.6 ms) |
| dendrogram k=5 | 1.00 (94.2 ms) | — | 1.75 | — | — | — | — | 0.30 | — | **clustering** (0.30×, 28.3 ms) |
| dendrogram k=10 | 1.00 (82.5 ms) | — | 2.15 | — | — | — | — | 0.38 | — | **clustering** (0.38×, 31.4 ms) |
| condensed k=2 | 1.00 (107 ms) | — | — | — | — | — | — | 0.45 | — | **clustering** (0.45×, 47.9 ms) |
| condensed k=5 | 1.00 (94.1 ms) | — | — | — | — | — | — | 0.30 | — | **clustering** (0.30×, 28.5 ms) |
| condensed k=10 | 1.00 (82.5 ms) | — | — | — | — | — | — | 0.38 | — | **clustering** (0.38×, 31.7 ms) |
| hdbscan k=2 ‡ | 1.00 (107 ms) | — | — | — | — | — | — | 0.45 † | — | — |
| hdbscan k=5 ‡ | 1.00 (94.1 ms) | — | — | — | — | — | — | 0.30 † | — | — |
| hdbscan k=10 ‡ | 1.00 (82.5 ms) | — | — | — | — | — | — | 0.39 † | — | — |
| kmeans | 1.00 (2.66 ms) | — | — | — | — | — | — | 1.26 | — | **ffcl** (1.00×, 2.66 ms) |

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
| 1 | mst_single k=2 ‡ | 1.00 (26.1 ms) | — | — | — | — | — | — | — | — | — |
| 1 | kmedoids ‡ | 1.00 (233 ms) | — | — | — | — | — | — | — | — | — |
| 2 | mst_single k=2 ‡ | 1.00 (16.3 ms) | — | — | — | — | — | — | — | — | — |
| 2 | kmedoids ‡ | 1.00 (207 ms) | — | — | — | — | — | — | — | — | — |
| 3 | mst_single k=2 ‡ | 1.00 (38.2 ms) | — | — | — | — | — | — | — | — | — |
| 3 | kmedoids ‡ | 1.00 (200 ms) | — | — | — | — | — | — | — | — | — |
| 4 | mst_single k=2 ‡ | 1.00 (65.4 ms) | — | — | — | — | — | — | — | — | — |
| 4 | kmedoids ‡ | 1.00 (209 ms) | — | — | — | — | — | — | — | — | — |
| 10 | mst_single k=2 ‡ | 1.00 (267 ms) | — | — | — | — | — | — | — | — | — |
| 10 | kmedoids ‡ | 1.00 (215 ms) | — | — | — | — | — | — | — | — | — |

### 6 threads

| dim | workload | ffcl | pico | arborx | pdbscan | wangyiqiu | mlpack | sklearn | clustering | eleobert | winner |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | mst_single k=2 ‡ | 1.00 (24.4 ms) | — | — | — | — | — | — | — | — | — |
| 1 | kmedoids ‡ | 1.00 (73.1 ms) | — | — | — | — | — | — | — | — | — |
| 2 | mst_single k=2 ‡ | 1.00 (15.2 ms) | — | — | — | — | — | — | — | — | — |
| 2 | kmedoids ‡ | 1.00 (70.3 ms) | — | — | — | — | — | — | — | — | — |
| 3 | mst_single k=2 ‡ | 1.00 (35.0 ms) | — | — | — | — | — | — | — | — | — |
| 3 | kmedoids ‡ | 1.00 (68.7 ms) | — | — | — | — | — | — | — | — | — |
| 4 | mst_single k=2 ‡ | 1.00 (59.3 ms) | — | — | — | — | — | — | — | — | — |
| 4 | kmedoids ‡ | 1.00 (66.0 ms) | — | — | — | — | — | — | — | — | — |
| 10 | mst_single k=2 ‡ | 1.00 (218 ms) | — | — | — | — | — | — | — | — | — |
| 10 | kmedoids ‡ | 1.00 (65.5 ms) | — | — | — | — | — | — | — | — | — |

## Findings

FFCL is fastest in **71 of 140** comparable cells, median rank **1**, geometric mean **1.25×** off the best measured library (FFCL time ÷ the fastest time in the cell, 1.00 where FFCL wins).

The other **50** rows (‡) have no complete reference cell, so FFCL is the only entrant and the winner column is a dash rather than `ffcl`. They are excluded from the ranks below, which compare measured libraries only.

| workload | FFCL median rank | fastest measured reference |
|---|---|---|
| build | 2 | arborx (5/10) |
| knn | 2 | arborx (6/10) |
| radius | 2 | arborx (5/10) |
| dbscan | 1 | clustering (6/10) |
| mst | 2 | arborx (17/30) |
| dendrogram | 2 | arborx (17/30) |
| condensed | 1 | clustering (30/30) |
| kmeans | 2 | clustering (10/10) |

### By workload

| workload | against | mean ratio (library ÷ FFCL) | cells |
|---|---|---|---|
| build | pico | 0.86× | 5 |
| build | arborx | 0.73× | 10 |
| knn | pico | 0.80× | 5 |
| knn | arborx | 1.19× | 10 |
| radius | pico | 0.68× | 5 |
| radius | arborx | 1.98× | 10 |
| dbscan | arborx | 2.21× | 8 |
| dbscan | pdbscan | 1.90× | 8 |
| dbscan | eleobert | 2.08× | 2 |
| dbscan | clustering | 2.11× | 10 |
| mst | arborx | 1.17× | 30 |
| mst | wangyiqiu | 2.04× | 20 |
| mst | clustering | 1.14× | 30 |
| dendrogram | arborx | 1.17× | 30 |
| dendrogram | wangyiqiu | 1.99× | 20 |
| dendrogram | clustering | 1.08× | 30 |
| condensed | clustering | 1.08× | 30 |
| kmeans | mlpack | 6.13× | 5 |
| kmeans | sklearn | 2.14× | 5 |
| kmeans | clustering | 0.72× | 10 |

A ratio below 1 means that library is faster than FFCL on those rows, above 1 slower — the same direction as the tables.

Cells where a measured reference is more than 1.5× faster than FFCL (ratio < 0.67):

| library | row | samples | features | threads | ratio |
|---|---|---|---|---|---|
| clustering | condensed k=5 | 10000 | 10 | 1 | 0.26 |
| clustering | dendrogram k=5 | 10000 | 10 | 1 | 0.28 |
| clustering | mst k=5 | 10000 | 10 | 1 | 0.29 |
| clustering | kmeans | 10000 | 3 | 1 | 0.29 |
| clustering | dendrogram k=5 | 10000 | 10 | 6 | 0.30 |
| clustering | mst k=5 | 10000 | 10 | 6 | 0.30 |
| clustering | condensed k=5 | 10000 | 10 | 6 | 0.30 |
| clustering | condensed k=10 | 10000 | 10 | 1 | 0.33 |
| clustering | kmeans | 10000 | 4 | 1 | 0.35 |
| clustering | mst k=10 | 10000 | 10 | 1 | 0.35 |
| clustering | dendrogram k=10 | 10000 | 10 | 1 | 0.35 |
| clustering | kmeans | 10000 | 2 | 1 | 0.36 |
| clustering | kmeans | 10000 | 1 | 1 | 0.37 |
| clustering | dendrogram k=2 | 10000 | 10 | 1 | 0.38 |
| clustering | dendrogram k=10 | 10000 | 10 | 6 | 0.38 |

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

