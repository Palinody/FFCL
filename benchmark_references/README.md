# FFCL against the reference libraries

FFCL against the reference libraries under `benchmark_references/`, at 10 000 samples, five feature counts, one and six threads. Every table is a pure function of the cell files; nothing is hand-edited.

## How to read this

- **CPU** Intel(R) Core(TM) i5-9600KF CPU @ 3.70GHz, 6 physical cores, 6 hardware threads (no SMT), governor `performance`.
- **Compiler** g++-16 (Ubuntu 16-20260315-1ubuntu1~22~ppa1) 16.0.1 20260315 (experimental) [trunk r16-8100-g3aca3bae8ee] for FFCL; the reference adapters build at `-O3 -march=native`.
- **Ratio convention**: every library cell is **FFCL time ÷ library time**. `> 1` means the library is faster, `< 1` means slower, and the FFCL column is `1.00`. The FFCL cell also shows its absolute ms and the winner cell the winner's absolute ms, so `library_ms = ffcl_ms / ratio` recovers any number.
- **Timing**: 3 tries per dataset; a cell is the geometric mean over the 7 datasets of the per-dataset mean, in ms. A multi-thread cell is the best of 3 whole runs, ranked by median.
- **Datasets**: the 7 generated sets, 10 000 samples each, at 1, 2, 3, 4 and 10 features. `kmedoids` and the single-tree MST are capped at 5 000 samples.
- **Leaf size**: each library's own default. FFCL's is `max(16, sqrt(n)/3)` — 33 at 10 000 samples — and the reference adapters use 40. mlpack's DBSCAN cannot be set and stays at its own 20.
- **Threads**: 1 and 6, pinned with `taskset` to one hardware thread per physical core, `OMP_NUM_THREADS` / `PARLAY_NUM_THREADS` set per row and the OpenMP threads bound with `OMP_PROC_BIND=true OMP_PLACES=cores`. pico_tree, mlpack and the Python rows are single-threaded by construction and appear in the one-thread tables only.
- **Cumulative rows**: every row is timed from the raw dataset to its own result, including the index build and, for the tree rows, the core distances and the MST. The two exceptions are the query-only `knn` and `radius` rows.
- **Conventions**: kNN 1 000 queries at k = 2; radius 1 000 queries at radius 0.5; DBSCAN radius 0.5 with `min_pts` = 5 (FFCL at `min_samples` = 4); HDBSCAN `min_cluster_size` = 20; KMeans 8 centroids, k-means++ / `n_init=1`; KMedoids 8 medoids, FasterPAM. `k` is the mutual-reachability k of the MST, dendrogram, condensed and HDBSCAN rows only.
- **† marks a partial row**: ArborX's and pargeo's HDBSCAN stop at the dendrogram, and mlpack's MST is a plain Euclidean one. Partial rows are shown but excluded from the winner column.
- **Two references per family.** This pass measures the two best libraries for each workload: pico_tree and ArborX for build/kNN/radius, ArborX and pdbscan for DBSCAN, ArborX and pargeo for MST/dendrogram/HDBSCAN, mlpack and sklearn for KMeans. KMedoids has no reference here. nanoflann, FLANN, scipy, the Python `hdbscan` and sklearn_extra still build and can be measured one cell at a time with the per-cell CLI below.

## Tables

## 1-D

### 10000 samples, 1 thread

| workload | ffcl | pico | arborx | mlpack | sklearn | winner |
|---|---|---|---|---|---|---|
| build | 1.00 (0.582911 ms) | 1.35 | 1.07 | — | — | **pico** (1.35×, 0.431285 ms) |
| knn | 1.00 (0.290554 ms) | 1.23 | 1.17 | — | — | **pico** (1.23×, 0.236524 ms) |
| radius | 1.00 (3.90 ms) | 1.25 | 0.50 | — | — | **pico** (1.25×, 3.12 ms) |
| dbscan | 1.00 (0.316718 ms) | — | 0.23 | — | — | **arborx** (0.23×, 1.40 ms) |
| mst k=2 | 1.00 (9.12 ms) | — | 0.90 | — | — | **arborx** (0.90×, 10.1 ms) |
| mst k=5 | 1.00 (9.97 ms) | — | 0.98 | — | — | **arborx** (0.98×, 10.2 ms) |
| mst k=10 | 1.00 (9.30 ms) | — | 0.77 | — | — | **arborx** (0.77×, 12.1 ms) |
| dendrogram k=2 | 1.00 (9.85 ms) | — | 0.92 | — | — | **arborx** (0.92×, 10.7 ms) |
| dendrogram k=5 | 1.00 (10.6 ms) | — | 0.99 | — | — | **arborx** (0.99×, 10.8 ms) |
| dendrogram k=10 | 1.00 (9.99 ms) | — | 0.77 | — | — | **arborx** (0.77×, 13.0 ms) |
| condensed k=2 | 1.00 (9.85 ms) | — | — | — | — | — |
| condensed k=5 | 1.00 (10.7 ms) | — | — | — | — | — |
| condensed k=10 | 1.00 (9.94 ms) | — | — | — | — | — |
| hdbscan k=2 | 1.00 (10.1 ms) | — | 0.91 † | — | — | — |
| hdbscan k=5 | 1.00 (10.9 ms) | — | 0.99 † | — | — | — |
| hdbscan k=10 | 1.00 (10.1 ms) | — | 0.77 † | — | — | — |
| kmeans | 1.00 (2.69 ms) | — | — | 0.08 | 0.41 | **sklearn** (0.41×, 6.53 ms) |

### 10000 samples, 6 threads

| workload | ffcl | arborx | winner |
|---|---|---|---|
| build | 1.00 (0.586374 ms) | 2.60 | **arborx** (2.60×, 0.225795 ms) |
| knn | 1.00 (0.062811 ms) | 0.62 | **arborx** (0.62×, 0.101381 ms) |
| radius | 1.00 (0.724019 ms) | 0.39 | **arborx** (0.39×, 1.84 ms) |
| dbscan | 1.00 (0.413177 ms) | 0.42 | **arborx** (0.42×, 0.985778 ms) |
| mst k=2 | 1.00 (3.78 ms) | 1.31 | **arborx** (1.31×, 2.88 ms) |
| mst k=5 | 1.00 (3.96 ms) | 1.58 | **arborx** (1.58×, 2.51 ms) |
| mst k=10 | 1.00 (3.72 ms) | 1.10 | **arborx** (1.10×, 3.39 ms) |
| dendrogram k=2 | 1.00 (4.75 ms) | 1.35 | **arborx** (1.35×, 3.51 ms) |
| dendrogram k=5 | 1.00 (4.64 ms) | 1.27 | **arborx** (1.27×, 3.65 ms) |
| dendrogram k=10 | 1.00 (4.29 ms) | 1.15 | **arborx** (1.15×, 3.72 ms) |
| condensed k=2 | 1.00 (4.54 ms) | — | — |
| condensed k=5 | 1.00 (4.77 ms) | — | — |
| condensed k=10 | 1.00 (4.46 ms) | — | — |
| hdbscan k=2 | 1.00 (4.73 ms) | 1.11 † | — |
| hdbscan k=5 | 1.00 (4.80 ms) | 1.09 † | — |
| hdbscan k=10 | 1.00 (4.52 ms) | 1.11 † | — |
| kmeans | 1.00 (0.778261 ms) | — | — |

## 2-D

### 10000 samples, 1 thread

| workload | ffcl | pico | arborx | pdbscan | pargeo | mlpack | sklearn | winner |
|---|---|---|---|---|---|---|---|---|
| build | 1.00 (0.700335 ms) | 1.34 | 0.92 | — | — | — | — | **pico** (1.34×, 0.521147 ms) |
| knn | 1.00 (0.345487 ms) | 1.03 | 1.01 | — | — | — | — | **pico** (1.03×, 0.334724 ms) |
| radius | 1.00 (1.14 ms) | 1.37 | 0.62 | — | — | — | — | **pico** (1.37×, 0.836178 ms) |
| dbscan | 1.00 (1.72 ms) | — | 0.19 | 0.23 | — | — | — | **pdbscan** (0.23×, 7.48 ms) |
| mst k=2 | 1.00 (15.9 ms) | — | 0.85 | — | 0.73 | — | — | **arborx** (0.85×, 18.6 ms) |
| mst k=5 | 1.00 (16.5 ms) | — | 0.84 | — | 0.54 | — | — | **arborx** (0.84×, 19.6 ms) |
| mst k=10 | 1.00 (15.1 ms) | — | 0.60 | — | 0.35 | — | — | **arborx** (0.60×, 25.0 ms) |
| dendrogram k=2 | 1.00 (16.5 ms) | — | 0.87 | — | 0.74 | — | — | **arborx** (0.87×, 19.1 ms) |
| dendrogram k=5 | 1.00 (17.2 ms) | — | 0.86 | — | 0.55 | — | — | **arborx** (0.86×, 20.0 ms) |
| dendrogram k=10 | 1.00 (15.7 ms) | — | 0.62 | — | 0.36 | — | — | **arborx** (0.62×, 25.4 ms) |
| condensed k=2 | 1.00 (16.6 ms) | — | — | — | — | — | — | — |
| condensed k=5 | 1.00 (17.1 ms) | — | — | — | — | — | — | — |
| condensed k=10 | 1.00 (15.7 ms) | — | — | — | — | — | — | — |
| hdbscan k=2 | 1.00 (16.9 ms) | — | 0.86 † | — | 0.75 † | — | — | — |
| hdbscan k=5 | 1.00 (17.3 ms) | — | 0.84 † | — | 0.55 † | — | — | — |
| hdbscan k=10 | 1.00 (15.8 ms) | — | 0.61 † | — | 0.36 † | — | — | — |
| kmeans | 1.00 (2.56 ms) | — | — | — | — | 0.09 | 0.31 | **sklearn** (0.31×, 8.17 ms) |

### 10000 samples, 6 threads

| workload | ffcl | arborx | pdbscan | pargeo | winner |
|---|---|---|---|---|---|
| build | 1.00 (0.660890 ms) | 1.62 | — | — | **arborx** (1.62×, 0.408250 ms) |
| knn | 1.00 (0.073404 ms) | 0.55 | — | — | **arborx** (0.55×, 0.132879 ms) |
| radius | 1.00 (0.228696 ms) | 0.36 | — | — | **arborx** (0.36×, 0.629072 ms) |
| dbscan | 1.00 (0.919389 ms) | 0.35 | 0.35 | — | **pdbscan** (0.35×, 2.60 ms) |
| mst k=2 | 1.00 (5.40 ms) | 1.07 | — | 0.73 | **arborx** (1.07×, 5.04 ms) |
| mst k=5 | 1.00 (5.35 ms) | 1.15 | — | 0.52 | **arborx** (1.15×, 4.66 ms) |
| mst k=10 | 1.00 (5.39 ms) | 0.87 | — | 0.40 | **arborx** (0.87×, 6.18 ms) |
| dendrogram k=2 | 1.00 (6.07 ms) | 1.08 | — | 0.78 | **arborx** (1.08×, 5.60 ms) |
| dendrogram k=5 | 1.00 (6.13 ms) | 1.13 | — | 0.56 | **arborx** (1.13×, 5.43 ms) |
| dendrogram k=10 | 1.00 (6.26 ms) | 1.00 | — | 0.46 | **arborx** (1.00×, 6.23 ms) |
| condensed k=2 | 1.00 (5.97 ms) | — | — | — | — |
| condensed k=5 | 1.00 (6.09 ms) | — | — | — | — |
| condensed k=10 | 1.00 (6.35 ms) | — | — | — | — |
| hdbscan k=2 | 1.00 (6.42 ms) | 1.14 † | — | 0.83 † | — |
| hdbscan k=5 | 1.00 (6.09 ms) | 0.99 † | — | 0.56 † | — |
| hdbscan k=10 | 1.00 (6.20 ms) | 0.82 † | — | 0.45 † | — |
| kmeans | 1.00 (0.863383 ms) | — | — | — | — |

## 3-D

### 10000 samples, 1 thread

| workload | ffcl | pico | arborx | pdbscan | pargeo | mlpack | sklearn | winner |
|---|---|---|---|---|---|---|---|---|
| build | 1.00 (0.706395 ms) | 1.14 | 0.88 | — | — | — | — | **pico** (1.14×, 0.619013 ms) |
| knn | 1.00 (0.488768 ms) | 1.02 | 0.85 | — | — | — | — | **pico** (1.02×, 0.480274 ms) |
| radius | 1.00 (0.809732 ms) | 1.38 | 0.54 | — | — | — | — | **pico** (1.38×, 0.585029 ms) |
| dbscan | 1.00 (5.08 ms) | — | 0.39 | 0.40 | — | — | — | **pdbscan** (0.40×, 12.7 ms) |
| mst k=2 | 1.00 (29.4 ms) | — | 0.84 | — | 0.73 | — | — | **arborx** (0.84×, 35.2 ms) |
| mst k=5 | 1.00 (28.9 ms) | — | 0.77 | — | 0.47 | — | — | **arborx** (0.77×, 37.6 ms) |
| mst k=10 | 1.00 (25.8 ms) | — | 0.53 | — | 0.29 | — | — | **arborx** (0.53×, 48.5 ms) |
| dendrogram k=2 | 1.00 (29.9 ms) | — | 0.85 | — | 0.73 | — | — | **arborx** (0.85×, 35.3 ms) |
| dendrogram k=5 | 1.00 (29.3 ms) | — | 0.77 | — | 0.46 | — | — | **arborx** (0.77×, 38.0 ms) |
| dendrogram k=10 | 1.00 (26.5 ms) | — | 0.54 | — | 0.30 | — | — | **arborx** (0.54×, 49.0 ms) |
| condensed k=2 | 1.00 (30.2 ms) | — | — | — | — | — | — | — |
| condensed k=5 | 1.00 (29.4 ms) | — | — | — | — | — | — | — |
| condensed k=10 | 1.00 (26.3 ms) | — | — | — | — | — | — | — |
| hdbscan k=2 | 1.00 (30.2 ms) | — | 0.83 † | — | 0.74 † | — | — | — |
| hdbscan k=5 | 1.00 (29.6 ms) | — | 0.77 † | — | 0.47 † | — | — | — |
| hdbscan k=10 | 1.00 (26.5 ms) | — | 0.54 † | — | 0.30 † | — | — | — |
| kmeans | 1.00 (4.73 ms) | — | — | — | — | 0.13 | 0.52 | **sklearn** (0.52×, 9.02 ms) |

### 10000 samples, 6 threads

| workload | ffcl | arborx | pdbscan | pargeo | winner |
|---|---|---|---|---|---|
| build | 1.00 (0.695504 ms) | 2.06 | — | — | **arborx** (2.06×, 0.337164 ms) |
| knn | 1.00 (0.100789 ms) | 0.59 | — | — | **arborx** (0.59×, 0.171916 ms) |
| radius | 1.00 (0.142516 ms) | 0.34 | — | — | **arborx** (0.34×, 0.425285 ms) |
| dbscan | 1.00 (2.94 ms) | 0.73 | 0.79 | — | **pdbscan** (0.79×, 3.72 ms) |
| mst k=2 | 1.00 (8.25 ms) | 1.02 | — | 0.66 | **arborx** (1.02×, 8.09 ms) |
| mst k=5 | 1.00 (7.78 ms) | 0.93 | — | 0.41 | **arborx** (0.93×, 8.33 ms) |
| mst k=10 | 1.00 (7.36 ms) | 0.72 | — | 0.29 | **arborx** (0.72×, 10.2 ms) |
| dendrogram k=2 | 1.00 (8.60 ms) | 1.04 | — | 0.67 | **arborx** (1.04×, 8.23 ms) |
| dendrogram k=5 | 1.00 (8.44 ms) | 0.95 | — | 0.43 | **arborx** (0.95×, 8.85 ms) |
| dendrogram k=10 | 1.00 (8.19 ms) | 0.76 | — | 0.32 | **arborx** (0.76×, 10.7 ms) |
| condensed k=2 | 1.00 (8.61 ms) | — | — | — | — |
| condensed k=5 | 1.00 (8.40 ms) | — | — | — | — |
| condensed k=10 | 1.00 (8.10 ms) | — | — | — | — |
| hdbscan k=2 | 1.00 (8.57 ms) | 0.99 † | — | 0.66 † | — |
| hdbscan k=5 | 1.00 (8.49 ms) | 0.91 † | — | 0.43 † | — |
| hdbscan k=10 | 1.00 (8.19 ms) | 0.70 † | — | 0.32 † | — |
| kmeans | 1.00 (1.04 ms) | — | — | — | — |

## 4-D

### 10000 samples, 1 thread

| workload | ffcl | pico | arborx | pdbscan | pargeo | mlpack | sklearn | winner |
|---|---|---|---|---|---|---|---|---|
| build | 1.00 (0.744544 ms) | 1.18 | 0.88 | — | — | — | — | **pico** (1.18×, 0.628631 ms) |
| knn | 1.00 (0.802636 ms) | 1.16 | 0.82 | — | — | — | — | **pico** (1.16×, 0.692157 ms) |
| radius | 1.00 (0.668637 ms) | 1.48 | 0.57 | — | — | — | — | **pico** (1.48×, 0.451045 ms) |
| dbscan | 1.00 (7.59 ms) | — | 0.69 | 0.62 | — | — | — | **arborx** (0.69×, 10.9 ms) |
| mst k=2 | 1.00 (58.4 ms) | — | 0.96 | — | 0.80 | — | — | **arborx** (0.96×, 60.6 ms) |
| mst k=5 | 1.00 (54.2 ms) | — | 0.81 | — | 0.50 | — | — | **arborx** (0.81×, 67.0 ms) |
| mst k=10 | 1.00 (49.3 ms) | — | 0.59 | — | 0.29 | — | — | **arborx** (0.59×, 84.2 ms) |
| dendrogram k=2 | 1.00 (59.5 ms) | — | 0.98 | — | 0.81 | — | — | **arborx** (0.98×, 60.8 ms) |
| dendrogram k=5 | 1.00 (55.3 ms) | — | 0.83 | — | 0.51 | — | — | **arborx** (0.83×, 67.0 ms) |
| dendrogram k=10 | 1.00 (49.0 ms) | — | 0.58 | — | 0.29 | — | — | **arborx** (0.58×, 85.1 ms) |
| condensed k=2 | 1.00 (59.0 ms) | — | — | — | — | — | — | — |
| condensed k=5 | 1.00 (55.0 ms) | — | — | — | — | — | — | — |
| condensed k=10 | 1.00 (49.2 ms) | — | — | — | — | — | — | — |
| hdbscan k=2 | 1.00 (59.8 ms) | — | 0.97 † | — | 0.81 † | — | — | — |
| hdbscan k=5 | 1.00 (55.1 ms) | — | 0.82 † | — | 0.51 † | — | — | — |
| hdbscan k=10 | 1.00 (49.1 ms) | — | 0.58 † | — | 0.29 † | — | — | — |
| kmeans | 1.00 (5.54 ms) | — | — | — | — | 0.12 | 0.54 | **sklearn** (0.54×, 10.2 ms) |

### 10000 samples, 6 threads

| workload | ffcl | arborx | pdbscan | pargeo | winner |
|---|---|---|---|---|---|
| build | 1.00 (0.737309 ms) | 1.73 | — | — | **arborx** (1.73×, 0.425453 ms) |
| knn | 1.00 (0.210015 ms) | 0.79 | — | — | **arborx** (0.79×, 0.264514 ms) |
| radius | 1.00 (0.129315 ms) | 0.40 | — | — | **arborx** (0.40×, 0.326236 ms) |
| dbscan | 1.00 (2.91 ms) | 0.84 | 0.81 | — | **arborx** (0.84×, 3.48 ms) |
| mst k=2 | 1.00 (14.1 ms) | 1.10 | — | 0.68 | **arborx** (1.10×, 12.9 ms) |
| mst k=5 | 1.00 (15.0 ms) | 1.07 | — | 0.50 | **arborx** (1.07×, 14.0 ms) |
| mst k=10 | 1.00 (13.0 ms) | 0.74 | — | 0.29 | **arborx** (0.74×, 17.6 ms) |
| dendrogram k=2 | 1.00 (14.8 ms) | 1.09 | — | 0.69 | **arborx** (1.09×, 13.7 ms) |
| dendrogram k=5 | 1.00 (14.7 ms) | 0.99 | — | 0.49 | **arborx** (0.99×, 14.8 ms) |
| dendrogram k=10 | 1.00 (13.7 ms) | 0.74 | — | 0.30 | **arborx** (0.74×, 18.6 ms) |
| condensed k=2 | 1.00 (15.8 ms) | — | — | — | — |
| condensed k=5 | 1.00 (15.4 ms) | — | — | — | — |
| condensed k=10 | 1.00 (13.0 ms) | — | — | — | — |
| hdbscan k=2 | 1.00 (14.3 ms) | 1.00 † | — | 0.67 † | — |
| hdbscan k=5 | 1.00 (15.2 ms) | 0.99 † | — | 0.50 † | — |
| hdbscan k=10 | 1.00 (12.9 ms) | 0.69 † | — | 0.28 † | — |
| kmeans | 1.00 (1.41 ms) | — | — | — | — |

## 10-D

### 10000 samples, 1 thread

| workload | ffcl | pico | arborx | pdbscan | pargeo | mlpack | sklearn | winner |
|---|---|---|---|---|---|---|---|---|
| build | 1.00 (0.920937 ms) | 0.87 | 0.75 | — | — | — | — | **pico** (0.87×, 1.06 ms) |
| knn | 1.00 (14.0 ms) | 1.29 | 0.88 | — | — | — | — | **pico** (1.29×, 10.8 ms) |
| radius | 1.00 (0.931731 ms) | 1.50 | 0.59 | — | — | — | — | **pico** (1.50×, 0.622835 ms) |
| dbscan | 1.00 (10.2 ms) | — | — | 0.53 | — | — | — | **pdbscan** (0.53×, 19.4 ms) |
| mst k=2 | 1.00 (539 ms) | — | 0.61 | — | 0.20 | — | — | **arborx** (0.61×, 880 ms) |
| mst k=5 | 1.00 (494 ms) | — | 0.53 | — | — | — | — | **arborx** (0.53×, 927 ms) |
| mst k=10 | 1.00 (431 ms) | — | 0.43 | — | — | — | — | **arborx** (0.43×, 998 ms) |
| dendrogram k=2 | 1.00 (555 ms) | — | 0.63 | — | 0.20 | — | — | **arborx** (0.63×, 880 ms) |
| dendrogram k=5 | 1.00 (496 ms) | — | 0.53 | — | — | — | — | **arborx** (0.53×, 928 ms) |
| dendrogram k=10 | 1.00 (436 ms) | — | 0.44 | — | — | — | — | **arborx** (0.44×, 1001 ms) |
| condensed k=2 | 1.00 (550 ms) | — | — | — | — | — | — | — |
| condensed k=5 | 1.00 (498 ms) | — | — | — | — | — | — | — |
| condensed k=10 | 1.00 (427 ms) | — | — | — | — | — | — | — |
| hdbscan k=2 | 1.00 (556 ms) | — | 0.63 † | — | 0.21 † | — | — | — |
| hdbscan k=5 | 1.00 (484 ms) | — | 0.52 † | — | — | — | — | — |
| hdbscan k=10 | 1.00 (421 ms) | — | 0.42 † | — | — | — | — | — |
| kmeans | 1.00 (13.5 ms) | — | — | — | — | 0.16 | 0.99 | **sklearn** (0.99×, 13.7 ms) |

### 10000 samples, 6 threads

| workload | ffcl | arborx | pdbscan | pargeo | winner |
|---|---|---|---|---|---|
| build | 1.00 (0.914401 ms) | 1.48 | — | — | **arborx** (1.48×, 0.615851 ms) |
| knn | 1.00 (2.49 ms) | 0.72 | — | — | **arborx** (0.72×, 3.44 ms) |
| radius | 1.00 (0.165380 ms) | 0.43 | — | — | **arborx** (0.43×, 0.387327 ms) |
| dbscan | 1.00 (4.08 ms) | — | 0.86 | — | **pdbscan** (0.86×, 4.75 ms) |
| mst k=2 | 1.00 (117 ms) | 0.64 | — | 0.18 | **arborx** (0.64×, 182 ms) |
| mst k=5 | 1.00 (102 ms) | 0.55 | — | — | **arborx** (0.55×, 186 ms) |
| mst k=10 | 1.00 (87.9 ms) | 0.43 | — | — | **arborx** (0.43×, 203 ms) |
| dendrogram k=2 | 1.00 (124 ms) | 0.68 | — | 0.19 | **arborx** (0.68×, 182 ms) |
| dendrogram k=5 | 1.00 (104 ms) | 0.55 | — | — | **arborx** (0.55×, 187 ms) |
| dendrogram k=10 | 1.00 (89.0 ms) | 0.44 | — | — | **arborx** (0.44×, 201 ms) |
| condensed k=2 | 1.00 (118 ms) | — | — | — | — |
| condensed k=5 | 1.00 (103 ms) | — | — | — | — |
| condensed k=10 | 1.00 (89.0 ms) | — | — | — | — |
| hdbscan k=2 | 1.00 (119 ms) | 0.65 † | — | 0.19 † | — |
| hdbscan k=5 | 1.00 (104 ms) | 0.55 † | — | — | — |
| hdbscan k=10 | 1.00 (89.1 ms) | 0.44 † | — | — | — |
| kmeans | 1.00 (2.80 ms) | — | — | — | — |

## Capped rows, 5 000 samples

The single-tree MST is quadratic in the sample count and KMedoids builds a full distance matrix, so both are measured at 5 000 samples only. The single-tree MST is at k = 2. Neither has a reference in this pass.

### 1 thread

| dim | mst_single k=2 | kmedoids |
|---|---|---|
| 1 | 28.2 | 243 |
| 2 | 15.2 | 205 |
| 3 | 27.3 | 219 |
| 4 | 53.4 | 206 |
| 10 | 283 | 222 |

### 6 threads

| dim | mst_single k=2 | kmedoids |
|---|---|---|
| 1 | 28.1 | 78.0 |
| 2 | 14.1 | 75.4 |
| 3 | 25.9 | 77.0 |
| 4 | 49.7 | 74.8 |
| 10 | 245 | 71.6 |

## Findings

FFCL is fastest in **70 of 105** comparable cells, median rank **1**, median **1.08×** off the best measured library.

| workload | FFCL median rank | fastest measured reference |
|---|---|---|
| build | 2 | arborx (5/10) |
| knn | 2 | pico (5/10) |
| radius | 2 | pico (5/10) |
| dbscan | 1 | pdbscan (6/10) |
| mst | 1 | arborx (30/30) |
| dendrogram | 1 | arborx (30/30) |
| kmeans | 1 | sklearn (5/5) |

### By workload

| workload | against | FFCL speedup (geometric mean) | cells |
|---|---|---|---|
| build | pico | 0.86× | 5 |
| build | arborx | 0.77× | 10 |
| knn | pico | 0.88× | 5 |
| knn | arborx | 1.28× | 10 |
| radius | pico | 0.72× | 5 |
| radius | arborx | 2.16× | 10 |
| dbscan | arborx | 2.36× | 8 |
| dbscan | pdbscan | 1.90× | 8 |
| mst | arborx | 1.24× | 30 |
| mst | pargeo | 2.29× | 20 |
| dendrogram | arborx | 1.23× | 30 |
| dendrogram | pargeo | 2.21× | 20 |
| hdbscan | arborx | 1.28× | 30 |
| hdbscan | pargeo | 2.21× | 20 |
| kmeans | mlpack | 8.85× | 5 |
| kmeans | sklearn | 1.94× | 5 |

A speedup above 1 means FFCL is faster than that library on that row.

Cells where a measured library is more than 1.5× faster than FFCL:

| library | row | samples | features | threads | ratio |
|---|---|---|---|---|---|
| mlpack | kmeans | 10000 | 1 | 1 | 0.08 |
| mlpack | kmeans | 10000 | 2 | 1 | 0.09 |
| mlpack | kmeans | 10000 | 4 | 1 | 0.12 |
| mlpack | kmeans | 10000 | 3 | 1 | 0.13 |
| mlpack | kmeans | 10000 | 10 | 1 | 0.16 |
| pargeo | mst k=2 | 10000 | 10 | 6 | 0.18 |
| arborx | dbscan | 10000 | 2 | 1 | 0.19 |
| pargeo | dendrogram k=2 | 10000 | 10 | 6 | 0.19 |
| pargeo | mst k=2 | 10000 | 10 | 1 | 0.20 |
| pargeo | dendrogram k=2 | 10000 | 10 | 1 | 0.20 |
| arborx | dbscan | 10000 | 1 | 1 | 0.23 |
| pdbscan | dbscan | 10000 | 2 | 1 | 0.23 |
| pargeo | dendrogram k=10 | 10000 | 4 | 1 | 0.29 |
| pargeo | mst k=10 | 10000 | 4 | 6 | 0.29 |
| pargeo | mst k=10 | 10000 | 3 | 6 | 0.29 |

## What this replaced

The two former reports, `ffcl-benchmark-report.md` (the scaling matrix) and `ffcl-nine-steps-report.md` (the before/after of the nine upstream-gap changes), were folded into this one document and deleted. The scaling matrix is the tables above; the nine-steps before/after numbers belonged to a different branch and are not reproducible from this checkout, so they are not carried over as a table.
The old runners and aggregators (`run_references.sh`, `run_ffcl_dbscan4.sh`, `run_pargeo_matrix.sh`, `run_matrix.sh`, `aggregate_references.py`, `aggregate_pargeo_matrix.py`, `CompareHDBSCAN.py` and the `BoruvkasRunner` driver) were removed: they each re-ran a whole matrix and merged ad-hoc files, which the per-cell CLI and the cell store replace. One cell is now one command and one file.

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

## Caveats

- **mlpack's MST is a plain Euclidean MST**, not a mutual-reachability one, so its row is marked †.
- **ArborX's HDBSCAN stops at the dendrogram** (no flat-cluster extraction) and **pargeo's stops at the dendrogram** (no condensed tree, no labels), so both are marked †. There is no full HDBSCAN reference in this pass; the Python `hdbscan` row can be added per cell.
- **ArborX runs in single precision.** `ArborX::Point<D>` is `float` by default and the mutual-reachability code hardcodes `float` core distances. The adapter converts the double datasets once, outside the timed region; every other library and FFCL use double.
- **Empty cells on purpose**: pargeo and pdbscan have no 1-D row (pargeo instantiates `hdbscan<dim>()` for dim 2 to 20, pdbscan's grid needs two features); ArborX's DBSCAN is grid based and refuses more than a handful of dimensions; pico_tree is a kNN/radius index only.
- **One executable per library**, because linking mlpack/armadillo next to nanoflann slowed the nanoflann 4-D kNN loop by 26%, and pdbscan and pargeo vendor clashing parlay schedulers.

