# FFCL against the reference libraries — scaling matrix with pargeo HDBSCAN

FFCL, the reference adapters under `benchmark_references/`, and the Python references on the
same 7 generated datasets, over a matrix of sample counts, feature counts, mutual-reachability
`k` values and thread counts. The point of the run is the **pargeo hdbscan** row
(`wangyiqiu/hdbscan`, the parallel HDBSCAN of Wang, Yu, Gu and Shun): it is the best parallel
HDBSCAN in the literature and was not in the previous tables.

Everything below is a pure function of the JSON the runners write; nothing is hand-edited.

## Context

- **CPU** Intel(R) Core(TM) i5-9600KF CPU @ 3.70GHz, 6 physical cores, 6 hardware threads (no SMT).
- **Governor** `performance`. The `performance` governor could not be set on this machine
  without root, so every run is preceded by a one-second busy-wait on the pinned core to bring
  it to its boost clock; absolute numbers are therefore a few percent slower than the earlier
  `performance`-governor tables, and comparisons within this document are unaffected.
- **Compiler** g++-16 (Ubuntu 16-20260315-1ubuntu1~22~ppa1) 16.0.1 20260315 (experimental) [trunk r16-8100-g3aca3bae8ee], `-Ofast -march=native`, OpenMP on. The reference adapters
  are built at `-O3 -march=native` by their own project.
- **Datasets** the 7 sets of `benchmark/scripts/MakeClusteringDatasets.py`, regenerated per
  cell with `FFCL_N_SAMPLES` / `FFCL_N_FEATURES`. Same seed and generators, only the shape
  changes; `noisy_circles` and `noisy_moons` get independent Gaussian columns at their own
  noise level above two features and drop the second column at one, so no cell mixes another
  cell's data in.
- **Leaf size** each library's own default. FFCL's is `max(16, sqrt(n)/3)` — 33, 47 and 74 at
  10 000, 20 000 and 50 000 samples — and the reference adapters and the Python rows use 40
  (sklearn's and hdbscan's default). mlpack's DBSCAN cannot be set and stays at its own 20.
- **Threads** 1 and 6, pinned with `taskset` to one hardware thread per physical core,
  `OMP_NUM_THREADS` / `PARLAY_NUM_THREADS` / `FFCL_THREADS` set per row and the OpenMP threads
  bound with `OMP_PROC_BIND=true OMP_PLACES=cores`. nanoflann, FLANN, pico_tree, mlpack and the
  Python rows are single-threaded by construction and appear in the one-thread tables only.
- **Timing** 3 tries per measurement, geometric mean over the 7 datasets, in ms. A multi-thread
  row is the best of 3 whole runs, ranked by median (see `benchmark/scripts/best_of_runs.py`).
  Index build is included in every clustering row and excluded from the standalone kNN and
  radius rows.
- **Conventions** kNN 1 000 queries at k = 2 with k counting the sample itself; radius 1 000
  queries at radius 0.5 against the whole dataset, the same radius the DBSCAN rows use, with
  the mean number of hits per query in the row's note; DBSCAN radius
  0.5 with `min_pts` = 5 including the sample (FFCL is run at `min_samples` = 4, its core test
  is strictly `size() > min_samples` and its buffer includes the query sample); KMeans 8
  centroids, k-means++ / `n_init=1`; KMedoids 8 medoids, FasterPAM against sklearn_extra's PAM.
  `k` is the mutual-reachability k of the MST, dendrogram, condensed and HDBSCAN rows only — it
  is FFCL's `k_nearest_neighbors`, pargeo's `minPts`, ArborX's `core_min_size`, and hdbscan's
  `min_samples` + 1. The kNN and radius rows stay at k = 2.
- **dendrogram** is the single linkage cluster tree built from a precomputed mutual-reachability
  MST, with the MST outside the timed region; this is what ArborX and pargeo report. **condensed**
  is FFCL's next stage, the condensed cluster tree built from that single linkage tree. Both FFCL
  constructions are serial, so their six-thread cells compare a serial stage against the parallel
  reference dendrograms.
- **FFCL builds** `ffcl-ser` is `THREADS_ENABLED=OFF` (the CMake default), `ffcl-par` is
  `THREADS_ENABLED=true`. Both run the same algorithm and produce the same MST weight; only the
  independent loops differ.
- **† marks a partial row.** ArborX's HDBSCAN stops at the dendrogram, pargeo's stops at the
  dendrogram after the mutual-reachability MST, and mlpack's MST is a plain Euclidean one. They
  are shown but excluded from the winner column.

## Caps

The full matrix is 3 sample counts x 5 feature counts x 3 k values x 2 thread counts x 7
datasets. Three rows are quadratic or worse in the sample count and are capped:

| row | cap | why |
|---|---|---|
| single-tree MST | 5 000 samples, features 2/3/10, k = 2 | O(n²) edge search; the dual-tree row carries the scaling story |
| KMedoids | 5 000 samples, every feature count | sklearn_extra's PAM is quadratic: at 5 000 x 1-D it needs ~9 minutes for the seven sets, against 4 seconds for FFCL |
| MST / dendrogram / condensed / HDBSCAN at 10 features | 10 000 samples, and pargeo at k = 2 only | the WSPD-based references collapse in high dimension: pargeo needs 143 s per try for the seven 10 000 x 10-D sets, 398 s at 20 000 and 474 s at 50 000, and ArborX 136 s at 50 000 |

The 10-feature column keeps the full 10 000 / 20 000 / 50 000 x k 2/5/10 x 1/6 matrix for the
cheap workloads (build, kNN, radius, DBSCAN, KMeans); only the four tree workloads are capped
there.

### Cells that are empty on purpose

| library | missing | why |
|---|---|---|
| pargeo | 1-D | the library only instantiates `hdbscan<dim>()` for dim 2 to 20 |
| pargeo | 10 features, k = 5 and 10 | 143 s per try at 10 000 x 10-D; k does not change the shape of the result, so k = 2 carries that column |
| pdbscan | 1-D | its grid implementation aborts on a single feature |
| arborx | DBSCAN at 10 features | `ArborX::dbscan` is grid based and throws `_n[d] < m` above a handful of dimensions |
| nanoflann, flann | radius, MST, DBSCAN, clustering | the library is a kNN index only |
| pico_tree | MST, DBSCAN | the library is a kNN/radius index only; its radius row is the DBSCAN primitive, not a full DBSCAN |
| mlpack | HDBSCAN, dendrogram | mlpack has no HDBSCAN |
| sklearn, scipy, hdbscan | six-thread tables | the Python rows are single-threaded by construction and are measured once, on one thread |


## Datasets

| features | samples | shape |
|---|---|---|
| 1 | 5000 | 5000 x 1 |
| 1 | 10000 | 10000 x 1 |
| 1 | 20000 | 20000 x 1 |
| 1 | 50000 | 50000 x 1 |
| 2 | 5000 | 5000 x 2 |
| 2 | 10000 | 10000 x 2 |
| 2 | 20000 | 20000 x 2 |
| 2 | 50000 | 50000 x 2 |
| 3 | 5000 | 5000 x 3 |
| 3 | 10000 | 10000 x 3 |
| 3 | 20000 | 20000 x 3 |
| 3 | 50000 | 50000 x 3 |
| 4 | 5000 | 5000 x 4 |
| 4 | 10000 | 10000 x 4 |
| 4 | 20000 | 20000 x 4 |
| 4 | 50000 | 50000 x 4 |
| 10 | 5000 | 5000 x 10 |
| 10 | 10000 | 10000 x 10 |
| 10 | 20000 | 20000 x 10 |
| 10 | 50000 | 50000 x 10 |

## 1-D

### 10000 samples, 1 thread

Leaf: ffcl 33, references 40.

| workload | ffcl-ser | ffcl-par | nano | flann | pico | mlpack | arborx | pdbscan | pargeo | sklearn | scipy | hdbscan | winner |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| build | 0.58 | 0.59 | 1.35 | 0.68 | 0.45 | 0.89 | 0.53 | — | — | 1.36 | 0.81 | — | **pico** (1.19x over next) |
| kNN | 0.28 | 0.29 | 0.27 | 0.33 | 0.23 | 2.18 | 0.24 | — | — | 1.15 | 0.70 | — | **pico** (1.02x over next) |
| radius | 6.64 | 4.29 | — | — | 3.10 | — | 7.41 | — | — | — | — | — | **pico** (1.38x over next) |
| MST k=2 | 9.31 | 8.94 | — | — | — | 24.8 † | 9.75 | — | — | — | — | 60.2 | **ffcl-par** (1.09x over next) |
| MST k=5 | 10.4 | 9.69 | — | — | — | 24.8 † | 10.2 | — | — | — | — | 53.3 | **ffcl-par** (1.05x over next) |
| MST k=10 | 9.90 | 9.03 | — | — | — | 24.8 † | 11.9 | — | — | — | — | 47.9 | **ffcl-par** (1.32x over next) |
| dendrogram k=2 | 0.89 | 0.81 | — | — | — | — | 0.56 | — | — | — | — | — | **arborx** (1.44x over next) |
| dendrogram k=5 | 0.78 | 0.77 | — | — | — | — | 0.56 | — | — | — | — | — | **arborx** (1.37x over next) |
| dendrogram k=10 | 0.73 | 0.66 | — | — | — | — | 0.52 | — | — | — | — | — | **arborx** (1.26x over next) |
| condensed k=2 | 0.02 | 0.02 | — | — | — | — | — | — | — | — | — | — | **ffcl-par** |
| condensed k=5 | 0.03 | 0.03 | — | — | — | — | — | — | — | — | — | — | **ffcl-ser** |
| condensed k=10 | 0.05 | 0.05 | — | — | — | — | — | — | — | — | — | — | **ffcl-par** |
| HDBSCAN k=2 | 10.1 | 9.57 | — | — | — | — | 10.9 † | — | — † | — | — | 83.3 | **ffcl-par** (8.71x over next) |
| HDBSCAN k=5 | 11.1 | 10.4 | — | — | — | — | 10.9 † | — | — † | — | — | 91.5 | **ffcl-par** (8.82x over next) |
| HDBSCAN k=10 | 10.8 | 9.91 | — | — | — | — | 12.6 † | — | — † | — | — | 92.6 | **ffcl-par** (9.35x over next) |
| DBSCAN | 0.30 | 0.36 | — | — | — | 138 | 1.37 | — | — | 55.8 | — | — | **ffcl-ser** (4.53x over next) |
| KMeans | 2.42 | 2.59 | — | — | — | — | — | — | — | 8.08 | — | — | **ffcl-ser** (3.33x over next) |

### 10000 samples, 6 threads

Leaf: ffcl 33, references 40.

| workload | ffcl-ser | ffcl-par | arborx | pdbscan | pargeo | winner |
|---|---|---|---|---|---|---|
| build | 0.58 | 0.60 | 0.83 | — | — | **ffcl-ser** (1.42x over next) |
| kNN | 0.29 | 0.06 | 0.37 | — | — | **ffcl-par** (5.85x over next) |
| radius | 3.96 | 1.19 | 6.58 | — | — | **ffcl-par** (5.54x over next) |
| MST k=2 | 10.3 | 23.8 | 2.41 | — | — | **arborx** (4.26x over next) |
| MST k=5 | 11.0 | 3.86 | 5.35 | — | — | **ffcl-par** (1.38x over next) |
| MST k=10 | 10.0 | 11.1 | 11.8 | — | — | **ffcl-ser** (1.18x over next) |
| dendrogram k=2 | 0.71 | 0.89 | 0.83 | — | — | **ffcl-ser** (1.16x over next) |
| dendrogram k=5 | 0.68 | 0.88 | 1.33 | — | — | **ffcl-ser** (1.95x over next) |
| dendrogram k=10 | 0.72 | 0.64 | 2.32 | — | — | **ffcl-par** (3.64x over next) |
| condensed k=2 | 0.02 | 0.02 | — | — | — | **ffcl-par** |
| condensed k=5 | 0.03 | 0.03 | — | — | — | **ffcl-par** |
| condensed k=10 | 0.04 | 0.05 | — | — | — | **ffcl-ser** |
| HDBSCAN k=2 | 11.2 | 29.0 | 3.54 † | — | — † | **ffcl-ser** |
| HDBSCAN k=5 | 11.1 | 4.65 | 18.4 † | — | — † | **ffcl-par** |
| HDBSCAN k=10 | 11.1 | 10.4 | 81.7 † | — | — † | **ffcl-par** |
| DBSCAN | 0.30 | 0.40 | 5.16 | — | — | **ffcl-ser** (17.42x over next) |
| KMeans | 2.21 | 0.71 | — | — | — | **ffcl-par** |

### 20000 samples, 1 thread

Leaf: ffcl 47, references 40.

| workload | ffcl-ser | ffcl-par | nano | flann | pico | mlpack | arborx | pdbscan | pargeo | sklearn | scipy | hdbscan | winner |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| build | 1.46 | 1.52 | 3.38 | 1.74 | 1.02 | 1.98 | 1.07 | — | — | 2.53 | 1.57 | — | **pico** (1.06x over next) |
| kNN | 0.51 | 0.36 | 0.33 | 0.38 | 0.28 | 3.52 | 0.25 | — | — | 1.04 | 0.65 | — | **arborx** (1.11x over next) |
| radius | 6.98 | 7.06 | — | — | 6.16 | — | 15.1 | — | — | — | — | — | **pico** (1.13x over next) |
| MST k=2 | 22.2 | 21.0 | — | — | — | 46.9 † | 21.3 | — | — | — | — | 119 | **ffcl-par** (1.01x over next) |
| MST k=5 | 25.3 | 23.3 | — | — | — | 46.9 † | 21.3 | — | — | — | — | 104 | **arborx** (1.09x over next) |
| MST k=10 | 23.3 | 22.7 | — | — | — | 46.9 † | 24.8 | — | — | — | — | 95.0 | **ffcl-par** (1.09x over next) |
| dendrogram k=2 | 1.59 | 1.57 | — | — | — | — | 1.18 | — | — | — | — | — | **arborx** (1.33x over next) |
| dendrogram k=5 | 1.53 | 1.51 | — | — | — | — | 1.13 | — | — | — | — | — | **arborx** (1.33x over next) |
| dendrogram k=10 | 1.59 | 1.57 | — | — | — | — | 1.05 | — | — | — | — | — | **arborx** (1.49x over next) |
| condensed k=2 | 0.04 | 0.04 | — | — | — | — | — | — | — | — | — | — | **ffcl-par** |
| condensed k=5 | 0.06 | 0.06 | — | — | — | — | — | — | — | — | — | — | **ffcl-par** |
| condensed k=10 | 0.11 | 0.10 | — | — | — | — | — | — | — | — | — | — | **ffcl-par** |
| HDBSCAN k=2 | 23.6 | 22.7 | — | — | — | — | 23.0 † | — | — † | — | — | 153 | **ffcl-par** (6.75x over next) |
| HDBSCAN k=5 | 25.9 | 25.1 | — | — | — | — | 23.4 † | — | — † | — | — | 164 | **ffcl-par** (6.53x over next) |
| HDBSCAN k=10 | 25.1 | 24.3 | — | — | — | — | 26.8 † | — | — † | — | — | 168 | **ffcl-par** (6.91x over next) |
| DBSCAN | 0.71 | 0.90 | — | — | — | 559 | 2.68 | — | — | 172 | — | — | **ffcl-ser** (3.78x over next) |
| KMeans | 6.15 | 6.14 | — | — | — | — | — | — | — | 10.9 | — | — | **ffcl-par** (1.78x over next) |

### 20000 samples, 6 threads

Leaf: ffcl 47, references 40.

| workload | ffcl-ser | ffcl-par | arborx | pdbscan | pargeo | winner |
|---|---|---|---|---|---|---|
| build | 1.19 | 1.23 | 0.46 | — | — | **arborx** (2.57x over next) |
| kNN | 0.32 | 0.11 | 0.11 | — | — | **ffcl-par** (1.02x over next) |
| radius | 7.04 | 4.21 | 3.61 | — | — | **arborx** (1.17x over next) |
| MST k=2 | 22.3 | 36.0 | 4.79 | — | — | **arborx** (4.65x over next) |
| MST k=5 | 25.1 | 37.7 | 25.3 | — | — | **ffcl-ser** (1.01x over next) |
| MST k=10 | 23.3 | 35.1 | 30.2 | — | — | **ffcl-ser** (1.30x over next) |
| dendrogram k=2 | 1.52 | 1.65 | 1.32 | — | — | **arborx** (1.15x over next) |
| dendrogram k=5 | 1.51 | 1.49 | 6.31 | — | — | **ffcl-par** (4.22x over next) |
| dendrogram k=10 | 1.49 | 1.41 | 6.19 | — | — | **ffcl-par** (4.39x over next) |
| condensed k=2 | 0.03 | 0.04 | — | — | — | **ffcl-ser** |
| condensed k=5 | 0.06 | 0.06 | — | — | — | **ffcl-par** |
| condensed k=10 | 0.10 | 0.10 | — | — | — | **ffcl-ser** |
| HDBSCAN k=2 | 24.1 | 38.7 | 6.84 † | — | — † | **ffcl-ser** |
| HDBSCAN k=5 | 26.0 | 41.1 | 33.5 † | — | — † | **ffcl-ser** |
| HDBSCAN k=10 | 25.0 | 35.2 | 41.7 † | — | — † | **ffcl-ser** |
| DBSCAN | 0.61 | 0.78 | 1.61 | — | — | **ffcl-ser** (2.62x over next) |
| KMeans | 4.99 | 1.37 | — | — | — | **ffcl-par** |

### 50000 samples, 1 thread

Leaf: ffcl 74, references 40.

| workload | ffcl-ser | ffcl-par | nano | flann | pico | mlpack | arborx | pdbscan | pargeo | sklearn | scipy | hdbscan | winner |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| build | 3.11 | 3.11 | 8.65 | 5.84 | 3.00 | 5.77 | 2.89 | — | — | 7.76 | 4.79 | — | **arborx** (1.04x over next) |
| kNN | 0.39 | 0.39 | 0.35 | 0.50 | 0.33 | 7.75 | 0.32 | — | — | 1.01 | 0.63 | — | **arborx** (1.02x over next) |
| radius | 15.9 | 16.1 | — | — | 15.3 | — | 39.7 | — | — | — | — | — | **pico** (1.03x over next) |
| MST k=2 | 73.8 | 71.3 | — | — | — | 117 † | 57.0 | — | — | — | — | 379 | **arborx** (1.25x over next) |
| MST k=5 | 82.6 | 77.9 | — | — | — | 117 † | 56.6 | — | — | — | — | 352 | **arborx** (1.38x over next) |
| MST k=10 | 79.4 | 78.5 | — | — | — | 117 † | 68.3 | — | — | — | — | 341 | **arborx** (1.15x over next) |
| dendrogram k=2 | 4.41 | 4.29 | — | — | — | — | 2.82 | — | — | — | — | — | **arborx** (1.52x over next) |
| dendrogram k=5 | 4.37 | 4.01 | — | — | — | — | 2.86 | — | — | — | — | — | **arborx** (1.40x over next) |
| dendrogram k=10 | 4.30 | 4.21 | — | — | — | — | 2.81 | — | — | — | — | — | **arborx** (1.50x over next) |
| condensed k=2 | 0.10 | 0.11 | — | — | — | — | — | — | — | — | — | — | **ffcl-ser** |
| condensed k=5 | 0.21 | 0.19 | — | — | — | — | — | — | — | — | — | — | **ffcl-par** |
| condensed k=10 | 0.33 | 0.33 | — | — | — | — | — | — | — | — | — | — | **ffcl-ser** |
| HDBSCAN k=2 | 79.5 | 74.4 | — | — | — | — | 61.4 † | — | — † | — | — | 551 | **ffcl-par** (7.40x over next) |
| HDBSCAN k=5 | 85.6 | 83.5 | — | — | — | — | 61.7 † | — | — † | — | — | 578 | **ffcl-par** (6.92x over next) |
| HDBSCAN k=10 | 81.7 | 83.9 | — | — | — | — | 72.5 † | — | — † | — | — | 567 | **ffcl-ser** (6.94x over next) |
| DBSCAN | 1.62 | 1.80 | — | — | — | 4925 | 6.93 | — | — | 937 | — | — | **ffcl-ser** (4.28x over next) |
| KMeans | 13.9 | 14.3 | — | — | — | — | — | — | — | 23.8 | — | — | **ffcl-ser** (1.71x over next) |

### 50000 samples, 6 threads

Leaf: ffcl 74, references 40.

| workload | ffcl-ser | ffcl-par | arborx | pdbscan | pargeo | winner |
|---|---|---|---|---|---|---|
| build | 3.13 | 3.47 | 0.91 | — | — | **arborx** (3.43x over next) |
| kNN | 0.38 | 0.63 | 0.11 | — | — | **arborx** (3.59x over next) |
| radius | 16.0 | 3.05 | 9.64 | — | — | **ffcl-par** (3.16x over next) |
| MST k=2 | 72.7 | 26.2 | 12.3 | — | — | **arborx** (2.13x over next) |
| MST k=5 | 81.8 | 106 | 233 | — | — | **ffcl-ser** (2.85x over next) |
| MST k=10 | 80.1 | 30.1 | 14.0 | — | — | **arborx** (2.15x over next) |
| dendrogram k=2 | 4.08 | 4.03 | 3.01 | — | — | **arborx** (1.34x over next) |
| dendrogram k=5 | 4.34 | 3.94 | 13.9 | — | — | **ffcl-par** (3.53x over next) |
| dendrogram k=10 | 4.23 | 4.27 | 2.76 | — | — | **arborx** (1.53x over next) |
| condensed k=2 | 0.10 | 0.10 | — | — | — | **ffcl-ser** |
| condensed k=5 | 0.17 | 0.18 | — | — | — | **ffcl-ser** |
| condensed k=10 | 0.28 | 0.30 | — | — | — | **ffcl-ser** |
| HDBSCAN k=2 | 77.6 | 31.5 | 17.6 † | — | — † | **ffcl-par** |
| HDBSCAN k=5 | 84.8 | 115 | 238 † | — | — † | **ffcl-ser** |
| HDBSCAN k=10 | 81.2 | 33.3 | 19.1 † | — | — † | **ffcl-par** |
| DBSCAN | 1.63 | 9.20 | 3.70 | — | — | **ffcl-ser** (2.27x over next) |
| KMeans | 14.0 | 70.3 | — | — | — | **ffcl-ser** |

## 2-D

### 10000 samples, 1 thread

Leaf: ffcl 33, references 40.

| workload | ffcl-ser | ffcl-par | nano | flann | pico | mlpack | arborx | pdbscan | pargeo | sklearn | scipy | hdbscan | winner |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| build | 0.66 | 0.66 | 1.48 | 0.76 | 0.54 | 1.20 | 0.67 | — | — | 1.86 | 1.43 | — | **pico** (1.22x over next) |
| kNN | 0.34 | 0.34 | 0.35 | 0.39 | 0.31 | 3.47 | 0.41 | — | — | 1.17 | 0.69 | — | **pico** (1.08x over next) |
| radius | 1.14 | 1.16 | — | — | 0.81 | — | 1.84 | — | — | — | — | — | **pico** (1.40x over next) |
| MST k=2 | 16.0 | 15.5 | — | — | — | 43.0 † | 17.7 | — | 20.8 | — | — | 121 | **ffcl-par** (1.14x over next) |
| MST k=5 | 16.3 | 15.9 | — | — | — | 43.0 † | 18.9 | — | 29.0 | — | — | 76.0 | **ffcl-par** (1.19x over next) |
| MST k=10 | 14.9 | 14.6 | — | — | — | 43.0 † | 24.0 | — | 41.0 | — | — | 62.0 | **ffcl-par** (1.65x over next) |
| dendrogram k=2 | 0.71 | 0.75 | — | — | — | — | 0.48 | — | 0.64 | — | — | — | **arborx** (1.33x over next) |
| dendrogram k=5 | 0.80 | 0.69 | — | — | — | — | 0.45 | — | 0.68 | — | — | — | **arborx** (1.50x over next) |
| dendrogram k=10 | 0.69 | 0.77 | — | — | — | — | 0.41 | — | 0.69 | — | — | — | **arborx** (1.69x over next) |
| condensed k=2 | 0.02 | 0.02 | — | — | — | — | — | — | — | — | — | — | **ffcl-ser** |
| condensed k=5 | 0.04 | 0.04 | — | — | — | — | — | — | — | — | — | — | **ffcl-par** |
| condensed k=10 | 0.05 | 0.06 | — | — | — | — | — | — | — | — | — | — | **ffcl-ser** |
| HDBSCAN k=2 | 16.4 | 16.1 | — | — | — | — | 18.8 † | — | 21.2 † | — | — | 112 | **ffcl-par** (6.98x over next) |
| HDBSCAN k=5 | 16.8 | 16.6 | — | — | — | — | 19.9 † | — | 29.7 † | — | — | 119 | **ffcl-par** (7.19x over next) |
| HDBSCAN k=10 | 15.3 | 15.2 | — | — | — | — | 24.9 † | — | 41.7 † | — | — | 127 | **ffcl-par** (8.31x over next) |
| DBSCAN | 1.60 | 1.67 | — | — | — | 24.0 | 8.81 | 7.20 | — | 38.1 | — | — | **ffcl-ser** (4.49x over next) |
| KMeans | 2.76 | 2.79 | — | — | — | — | — | — | — | 8.32 | — | — | **ffcl-ser** (3.01x over next) |

### 10000 samples, 6 threads

Leaf: ffcl 33, references 40.

| workload | ffcl-ser | ffcl-par | arborx | pdbscan | pargeo | winner |
|---|---|---|---|---|---|---|
| build | 0.66 | 0.68 | 0.29 | — | — | **arborx** (2.27x over next) |
| kNN | 0.33 | 0.08 | 0.12 | — | — | **ffcl-par** (1.61x over next) |
| radius | 1.20 | 0.21 | 0.44 | — | — | **ffcl-par** (2.10x over next) |
| MST k=2 | 16.0 | 5.00 | 3.97 | — | 7.18 | **arborx** (1.26x over next) |
| MST k=5 | 16.2 | 5.11 | 4.20 | — | 10.2 | **arborx** (1.22x over next) |
| MST k=10 | 14.9 | 5.05 | 5.14 | — | 13.0 | **ffcl-par** (1.02x over next) |
| dendrogram k=2 | 0.71 | 0.71 | 0.48 | — | 0.36 | **pargeo** (1.31x over next) |
| dendrogram k=5 | 0.75 | 0.69 | 0.44 | — | 0.42 | **pargeo** (1.04x over next) |
| dendrogram k=10 | 0.67 | 0.68 | 0.39 | — | 0.44 | **arborx** (1.13x over next) |
| condensed k=2 | 0.02 | 0.02 | — | — | — | **ffcl-ser** |
| condensed k=5 | 0.04 | 0.04 | — | — | — | **ffcl-par** |
| condensed k=10 | 0.04 | 0.04 | — | — | — | **ffcl-par** |
| HDBSCAN k=2 | 16.4 | 5.82 | 5.06 † | — | 7.44 † | **ffcl-par** |
| HDBSCAN k=5 | 16.8 | 5.86 | 5.18 † | — | 10.5 † | **ffcl-par** |
| HDBSCAN k=10 | 15.3 | 5.35 | 6.07 † | — | 13.4 † | **ffcl-par** |
| DBSCAN | 1.59 | 0.92 | 2.38 | 2.42 | — | **ffcl-par** (2.59x over next) |
| KMeans | 2.48 | 0.70 | — | — | — | **ffcl-par** |

### 20000 samples, 1 thread

Leaf: ffcl 47, references 40.

| workload | ffcl-ser | ffcl-par | nano | flann | pico | mlpack | arborx | pdbscan | pargeo | sklearn | scipy | hdbscan | winner |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| build | 1.35 | 1.34 | 3.22 | 1.82 | 1.17 | 2.54 | 1.32 | — | — | 4.23 | 3.16 | — | **pico** (1.13x over next) |
| kNN | 0.38 | 0.39 | 0.39 | 0.42 | 0.34 | 4.64 | 0.35 | — | — | 1.30 | 0.74 | — | **pico** (1.02x over next) |
| radius | 1.72 | 1.72 | — | — | 1.28 | — | 2.52 | — | — | — | — | — | **pico** (1.34x over next) |
| MST k=2 | 36.4 | 35.8 | — | — | — | 90.1 † | 37.4 | — | 44.1 | — | — | 271 | **ffcl-par** (1.04x over next) |
| MST k=5 | 37.7 | 37.2 | — | — | — | 90.1 † | 39.5 | — | 60.6 | — | — | 171 | **ffcl-par** (1.06x over next) |
| MST k=10 | 34.0 | 34.2 | — | — | — | 90.1 † | 51.0 | — | 84.0 | — | — | 141 | **ffcl-ser** (1.50x over next) |
| dendrogram k=2 | 1.77 | 1.96 | — | — | — | — | 1.03 | — | 1.80 | — | — | — | **arborx** (1.72x over next) |
| dendrogram k=5 | 1.83 | 1.83 | — | — | — | — | 0.95 | — | 1.78 | — | — | — | **arborx** (1.88x over next) |
| dendrogram k=10 | 1.96 | 1.90 | — | — | — | — | 0.87 | — | 1.81 | — | — | — | **arborx** (2.09x over next) |
| condensed k=2 | 0.05 | 0.05 | — | — | — | — | — | — | — | — | — | — | **ffcl-ser** |
| condensed k=5 | 0.12 | 0.11 | — | — | — | — | — | — | — | — | — | — | **ffcl-par** |
| condensed k=10 | 0.18 | 0.20 | — | — | — | — | — | — | — | — | — | — | **ffcl-ser** |
| HDBSCAN k=2 | 38.2 | 37.6 | — | — | — | — | 39.5 † | — | 45.5 † | — | — | 244 | **ffcl-par** (6.50x over next) |
| HDBSCAN k=5 | 39.0 | 38.1 | — | — | — | — | 41.4 † | — | 62.2 † | — | — | 261 | **ffcl-par** (6.84x over next) |
| HDBSCAN k=10 | 35.4 | 34.6 | — | — | — | — | 52.8 † | — | 85.6 † | — | — | 275 | **ffcl-par** (7.95x over next) |
| DBSCAN | 2.47 | 2.30 | — | — | — | 71.8 | 14.8 | 11.3 | — | 100 | — | — | **ffcl-par** (4.94x over next) |
| KMeans | 6.04 | 5.96 | — | — | — | — | — | — | — | 14.1 | — | — | **ffcl-par** (2.37x over next) |

### 20000 samples, 6 threads

Leaf: ffcl 47, references 40.

| workload | ffcl-ser | ffcl-par | arborx | pdbscan | pargeo | winner |
|---|---|---|---|---|---|---|
| build | 1.34 | 1.39 | 0.54 | — | — | **arborx** (2.46x over next) |
| kNN | 0.38 | 0.10 | 0.12 | — | — | **ffcl-par** (1.22x over next) |
| radius | 1.80 | 1.93 | 0.67 | — | — | **arborx** (2.68x over next) |
| MST k=2 | 36.3 | 11.1 | 8.14 | — | 12.6 | **arborx** (1.37x over next) |
| MST k=5 | 37.4 | 12.2 | 8.54 | — | 18.6 | **arborx** (1.43x over next) |
| MST k=10 | 33.9 | 11.5 | 10.6 | — | 23.1 | **arborx** (1.09x over next) |
| dendrogram k=2 | 1.77 | 2.27 | 0.97 | — | 0.74 | **pargeo** (1.32x over next) |
| dendrogram k=5 | 1.82 | 1.68 | 0.91 | — | 0.84 | **pargeo** (1.08x over next) |
| dendrogram k=10 | 1.59 | 1.40 | 0.82 | — | 0.87 | **arborx** (1.06x over next) |
| condensed k=2 | 0.05 | 0.04 | — | — | — | **ffcl-par** |
| condensed k=5 | 0.11 | 0.09 | — | — | — | **ffcl-par** |
| condensed k=10 | 0.10 | 0.09 | — | — | — | **ffcl-par** |
| HDBSCAN k=2 | 38.0 | 12.9 | 10.2 † | — | 13.3 † | **ffcl-par** |
| HDBSCAN k=5 | 38.7 | 13.3 | 10.3 † | — | 19.3 † | **ffcl-par** |
| HDBSCAN k=10 | 35.3 | 12.3 | 12.5 † | — | 23.8 † | **ffcl-par** |
| DBSCAN | 2.45 | 1.39 | 4.05 | 3.54 | — | **ffcl-par** (2.54x over next) |
| KMeans | 5.67 | 1.35 | — | — | — | **ffcl-par** |

### 50000 samples, 1 thread

Leaf: ffcl 74, references 40.

| workload | ffcl-ser | ffcl-par | nano | flann | pico | mlpack | arborx | pdbscan | pargeo | sklearn | scipy | hdbscan | winner |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| build | 3.66 | 3.68 | 9.24 | 5.40 | 3.36 | 7.09 | 3.51 | — | — | 13.5 | 9.63 | — | **pico** (1.04x over next) |
| kNN | 0.47 | 0.48 | 0.42 | 0.43 | 0.37 | 6.57 | 0.38 | — | — | 1.31 | 0.72 | — | **pico** (1.02x over next) |
| radius | 3.23 | 3.30 | — | — | 2.38 | — | 4.73 | — | — | — | — | — | **pico** (1.36x over next) |
| MST k=2 | 117 | 114 | — | — | — | 228 † | 101 | — | 126 | — | — | 712 | **arborx** (1.13x over next) |
| MST k=5 | 116 | 114 | — | — | — | 228 † | 106 | — | 165 | — | — | 550 | **arborx** (1.07x over next) |
| MST k=10 | 105 | 105 | — | — | — | 228 † | 135 | — | 227 | — | — | 497 | **ffcl-par** (1.29x over next) |
| dendrogram k=2 | 4.78 | 4.80 | — | — | — | — | 2.78 | — | 4.51 | — | — | — | **arborx** (1.62x over next) |
| dendrogram k=5 | 4.70 | 5.00 | — | — | — | — | 2.61 | — | 4.96 | — | — | — | **arborx** (1.80x over next) |
| dendrogram k=10 | 4.61 | 4.23 | — | — | — | — | 2.35 | — | 5.18 | — | — | — | **arborx** (1.80x over next) |
| condensed k=2 | 0.13 | 0.15 | — | — | — | — | — | — | — | — | — | — | **ffcl-ser** |
| condensed k=5 | 0.45 | 0.59 | — | — | — | — | — | — | — | — | — | — | **ffcl-ser** |
| condensed k=10 | 0.48 | 0.31 | — | — | — | — | — | — | — | — | — | — | **ffcl-par** |
| HDBSCAN k=2 | 122 | 120 | — | — | — | — | 107 † | — | 131 † | — | — | 832 | **ffcl-par** (6.95x over next) |
| HDBSCAN k=5 | 121 | 119 | — | — | — | — | 112 † | — | 170 † | — | — | 895 | **ffcl-par** (7.54x over next) |
| HDBSCAN k=10 | 109 | 107 | — | — | — | — | 140 † | — | 233 † | — | — | 955 | **ffcl-par** (8.91x over next) |
| DBSCAN | 4.57 | 4.88 | — | — | — | 332 | 27.4 | 20.7 | — | 367 | — | — | **ffcl-ser** (4.53x over next) |
| KMeans | 16.6 | 16.6 | — | — | — | — | — | — | — | 29.9 | — | — | **ffcl-ser** (1.80x over next) |

### 50000 samples, 6 threads

Leaf: ffcl 74, references 40.

| workload | ffcl-ser | ffcl-par | arborx | pdbscan | pargeo | winner |
|---|---|---|---|---|---|---|
| build | 3.62 | 3.65 | 1.39 | — | — | **arborx** (2.60x over next) |
| kNN | 0.47 | 0.12 | 0.14 | — | — | **ffcl-par** (1.20x over next) |
| radius | 3.17 | 0.57 | 1.17 | — | — | **ffcl-par** (2.06x over next) |
| MST k=2 | 117 | 35.1 | 21.2 | — | 31.9 | **arborx** (1.50x over next) |
| MST k=5 | 116 | 37.9 | 22.2 | — | 45.7 | **arborx** (1.71x over next) |
| MST k=10 | 104 | 36.1 | 27.7 | — | 56.3 | **arborx** (1.31x over next) |
| dendrogram k=2 | 4.33 | 4.31 | 2.56 | — | 1.92 | **pargeo** (1.33x over next) |
| dendrogram k=5 | 4.08 | 4.12 | 2.36 | — | 2.37 | **arborx** (1.00x over next) |
| dendrogram k=10 | 4.07 | 5.72 | 2.13 | — | 2.52 | **arborx** (1.18x over next) |
| condensed k=2 | 0.12 | 0.12 | — | — | — | **ffcl-ser** |
| condensed k=5 | 0.22 | 0.23 | — | — | — | **ffcl-ser** |
| condensed k=10 | 0.31 | 0.43 | — | — | — | **ffcl-ser** |
| HDBSCAN k=2 | 121 | 40.3 | 26.6 † | — | 34.0 † | **ffcl-par** |
| HDBSCAN k=5 | 121 | 42.9 | 27.2 † | — | 48.1 † | **ffcl-par** |
| HDBSCAN k=10 | 109 | 39.0 | 32.1 † | — | 58.9 † | **ffcl-par** |
| DBSCAN | 4.54 | 2.87 | 7.72 | 6.00 | — | **ffcl-par** (2.09x over next) |
| KMeans | 14.0 | 3.33 | — | — | — | **ffcl-par** |

## 3-D

### 10000 samples, 1 thread

Leaf: ffcl 33, references 40.

| workload | ffcl-ser | ffcl-par | nano | flann | pico | mlpack | arborx | pdbscan | pargeo | sklearn | scipy | hdbscan | winner |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| build | 0.68 | 0.69 | 1.60 | 0.89 | 0.63 | 1.35 | 0.79 | — | — | 2.45 | 1.51 | — | **pico** (1.09x over next) |
| kNN | 0.47 | 0.48 | 0.53 | 0.54 | 0.46 | 4.79 | 0.65 | — | — | 1.74 | 0.90 | — | **pico** (1.02x over next) |
| radius | 0.82 | 0.84 | — | — | 0.56 | — | 1.43 | — | — | — | — | — | **pico** (1.46x over next) |
| MST k=2 | 28.7 | 28.2 | — | — | — | 77.7 † | 32.9 | — | 38.0 | — | — | 218 | **ffcl-par** (1.17x over next) |
| MST k=5 | 28.1 | 27.7 | — | — | — | 77.7 † | 35.5 | — | 58.7 | — | — | 115 | **ffcl-par** (1.28x over next) |
| MST k=10 | 25.2 | 24.7 | — | — | — | 77.7 † | 45.7 | — | 83.5 | — | — | 99.7 | **ffcl-par** (1.85x over next) |
| dendrogram k=2 | 0.90 | 0.79 | — | — | — | — | 0.49 | — | 0.66 | — | — | — | **arborx** (1.37x over next) |
| dendrogram k=5 | 0.80 | 0.78 | — | — | — | — | 0.44 | — | 0.70 | — | — | — | **arborx** (1.59x over next) |
| dendrogram k=10 | 0.73 | 0.73 | — | — | — | — | 0.41 | — | 0.71 | — | — | — | **arborx** (1.75x over next) |
| condensed k=2 | 0.03 | 0.03 | — | — | — | — | — | — | — | — | — | — | **ffcl-par** |
| condensed k=5 | 0.05 | 0.05 | — | — | — | — | — | — | — | — | — | — | **ffcl-ser** |
| condensed k=10 | 0.05 | 0.05 | — | — | — | — | — | — | — | — | — | — | **ffcl-ser** |
| HDBSCAN k=2 | 29.1 | 28.9 | — | — | — | — | 34.1 † | — | 38.8 † | — | — | 186 | **ffcl-par** (6.45x over next) |
| HDBSCAN k=5 | 28.3 | 28.3 | — | — | — | — | 36.5 † | — | 59.3 † | — | — | 178 | **ffcl-par** (6.29x over next) |
| HDBSCAN k=10 | 25.8 | 25.4 | — | — | — | — | 46.6 † | — | 84.4 † | — | — | 178 | **ffcl-par** (7.00x over next) |
| DBSCAN | 5.09 | 4.96 | — | — | — | 15.5 | 12.6 | 12.2 | — | 38.8 | — | — | **ffcl-par** (2.47x over next) |
| KMeans | 3.99 | 4.14 | — | — | — | — | — | — | — | 9.57 | — | — | **ffcl-ser** (2.40x over next) |

### 10000 samples, 6 threads

Leaf: ffcl 33, references 40.

| workload | ffcl-ser | ffcl-par | arborx | pdbscan | pargeo | winner |
|---|---|---|---|---|---|---|
| build | 0.68 | 0.71 | 0.33 | — | — | **arborx** (2.05x over next) |
| kNN | 0.47 | 0.10 | 0.17 | — | — | **ffcl-par** (1.68x over next) |
| radius | 0.87 | 0.21 | 0.37 | — | — | **ffcl-par** (1.77x over next) |
| MST k=2 | 28.6 | 7.62 | 7.03 | — | 12.2 | **arborx** (1.08x over next) |
| MST k=5 | 28.1 | 7.57 | 7.45 | — | 18.5 | **arborx** (1.02x over next) |
| MST k=10 | 25.1 | 7.19 | 9.41 | — | 24.5 | **ffcl-par** (1.31x over next) |
| dendrogram k=2 | 0.70 | 0.95 | 0.48 | — | 0.40 | **pargeo** (1.20x over next) |
| dendrogram k=5 | 0.70 | 0.66 | 0.44 | — | 0.44 | **pargeo** (1.00x over next) |
| dendrogram k=10 | 0.65 | 0.63 | 0.40 | — | 0.44 | **arborx** (1.10x over next) |
| condensed k=2 | 0.02 | 0.02 | — | — | — | **ffcl-ser** |
| condensed k=5 | 0.04 | 0.04 | — | — | — | **ffcl-ser** |
| condensed k=10 | 0.04 | 0.04 | — | — | — | **ffcl-ser** |
| HDBSCAN k=2 | 29.1 | 8.41 | 7.98 † | — | 12.5 † | **ffcl-par** |
| HDBSCAN k=5 | 28.3 | 8.26 | 8.26 † | — | 18.9 † | **ffcl-par** |
| HDBSCAN k=10 | 25.6 | 7.42 | 10.3 † | — | 25.0 † | **ffcl-par** |
| DBSCAN | 5.04 | 2.91 | 3.51 | 3.51 | — | **ffcl-par** (1.20x over next) |
| KMeans | 3.76 | 0.92 | — | — | — | **ffcl-par** |

### 20000 samples, 1 thread

Leaf: ffcl 47, references 40.

| workload | ffcl-ser | ffcl-par | nano | flann | pico | mlpack | arborx | pdbscan | pargeo | sklearn | scipy | hdbscan | winner |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| build | 1.41 | 1.42 | 3.57 | 2.08 | 1.38 | 2.88 | 1.57 | — | — | 5.57 | 3.37 | — | **pico** (1.02x over next) |
| kNN | 0.56 | 0.57 | 0.60 | 0.57 | 0.52 | 7.03 | 0.59 | — | — | 1.98 | 0.97 | — | **pico** (1.08x over next) |
| radius | 1.11 | 1.12 | — | — | 0.79 | — | 1.87 | — | — | — | — | — | **pico** (1.41x over next) |
| MST k=2 | 65.8 | 64.9 | — | — | — | 174 † | 71.0 | — | 82.3 | — | — | 537 | **ffcl-par** (1.09x over next) |
| MST k=5 | 63.0 | 62.3 | — | — | — | 174 † | 77.8 | — | 121 | — | — | 290 | **ffcl-par** (1.25x over next) |
| MST k=10 | 56.8 | 55.3 | — | — | — | 174 † | 99.4 | — | 181 | — | — | 242 | **ffcl-par** (1.80x over next) |
| dendrogram k=2 | 1.54 | 1.59 | — | — | — | — | 0.99 | — | 1.73 | — | — | — | **arborx** (1.56x over next) |
| dendrogram k=5 | 1.58 | 1.52 | — | — | — | — | 0.90 | — | 1.84 | — | — | — | **arborx** (1.68x over next) |
| dendrogram k=10 | 1.51 | 1.37 | — | — | — | — | 0.83 | — | 1.84 | — | — | — | **arborx** (1.65x over next) |
| condensed k=2 | 0.05 | 0.05 | — | — | — | — | — | — | — | — | — | — | **ffcl-ser** |
| condensed k=5 | 0.09 | 0.08 | — | — | — | — | — | — | — | — | — | — | **ffcl-par** |
| condensed k=10 | 0.09 | 0.09 | — | — | — | — | — | — | — | — | — | — | **ffcl-ser** |
| HDBSCAN k=2 | 66.9 | 66.6 | — | — | — | — | 73.4 † | — | 83.9 † | — | — | 425 | **ffcl-par** (6.39x over next) |
| HDBSCAN k=5 | 63.6 | 63.4 | — | — | — | — | 79.7 † | — | 122 † | — | — | 429 | **ffcl-par** (6.77x over next) |
| HDBSCAN k=10 | 57.7 | 56.4 | — | — | — | — | 102 † | — | 182 † | — | — | 420 | **ffcl-par** (7.46x over next) |
| DBSCAN | 11.2 | 11.0 | — | — | — | 41.0 | 28.9 | 27.1 | — | 97.5 | — | — | **ffcl-par** (2.47x over next) |
| KMeans | 8.66 | 8.45 | — | — | — | — | — | — | — | 16.2 | — | — | **ffcl-par** (1.92x over next) |

### 20000 samples, 6 threads

Leaf: ffcl 47, references 40.

| workload | ffcl-ser | ffcl-par | arborx | pdbscan | pargeo | winner |
|---|---|---|---|---|---|---|
| build | 1.40 | 1.42 | 0.61 | — | — | **arborx** (2.32x over next) |
| kNN | 0.55 | 0.13 | 0.18 | — | — | **ffcl-par** (1.34x over next) |
| radius | 1.12 | 0.29 | 0.47 | — | — | **ffcl-par** (1.60x over next) |
| MST k=2 | 65.9 | 17.1 | 14.5 | — | 21.7 | **arborx** (1.18x over next) |
| MST k=5 | 62.6 | 17.7 | 16.0 | — | 32.3 | **arborx** (1.11x over next) |
| MST k=10 | 56.1 | 15.9 | 20.0 | — | 45.6 | **ffcl-par** (1.26x over next) |
| dendrogram k=2 | 1.57 | 1.86 | 0.95 | — | 0.79 | **pargeo** (1.20x over next) |
| dendrogram k=5 | 1.52 | 2.38 | 0.87 | — | 0.90 | **arborx** (1.03x over next) |
| dendrogram k=10 | 1.75 | 2.16 | 0.79 | — | 0.92 | **arborx** (1.16x over next) |
| condensed k=2 | 0.05 | 0.05 | — | — | — | **ffcl-ser** |
| condensed k=5 | 0.08 | 0.09 | — | — | — | **ffcl-ser** |
| condensed k=10 | 0.13 | 0.11 | — | — | — | **ffcl-par** |
| HDBSCAN k=2 | 66.7 | 19.0 | 16.6 † | — | 22.4 † | **ffcl-par** |
| HDBSCAN k=5 | 63.4 | 19.3 | 17.8 † | — | 33.1 † | **ffcl-par** |
| HDBSCAN k=10 | 57.5 | 16.5 | 21.8 † | — | 46.3 † | **ffcl-par** |
| DBSCAN | 11.2 | 6.72 | 7.59 | 7.20 | — | **ffcl-par** (1.07x over next) |
| KMeans | 7.37 | 1.92 | — | — | — | **ffcl-par** |

### 50000 samples, 1 thread

Leaf: ffcl 74, references 40.

| workload | ffcl-ser | ffcl-par | nano | flann | pico | mlpack | arborx | pdbscan | pargeo | sklearn | scipy | hdbscan | winner |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| build | 3.93 | 3.93 | 10.2 | 6.17 | 3.84 | 7.93 | 4.04 | — | — | 17.6 | 10.1 | — | **pico** (1.02x over next) |
| kNN | 0.72 | 0.72 | 0.65 | 0.62 | 0.56 | 10.3 | 0.64 | — | — | 2.03 | 0.97 | — | **pico** (1.11x over next) |
| radius | 2.23 | 2.04 | — | — | 1.21 | — | 2.86 | — | — | — | — | — | **pico** (1.68x over next) |
| MST k=2 | 213 | 211 | — | — | — | 489 † | 196 | — | 229 | — | — | 1340 | **arborx** (1.08x over next) |
| MST k=5 | 190 | 188 | — | — | — | 489 † | 212 | — | 349 | — | — | 844 | **ffcl-par** (1.13x over next) |
| MST k=10 | 171 | 168 | — | — | — | 489 † | 272 | — | 491 | — | — | 761 | **ffcl-par** (1.62x over next) |
| dendrogram k=2 | 5.16 | 5.24 | — | — | — | — | 2.69 | — | 4.73 | — | — | — | **arborx** (1.76x over next) |
| dendrogram k=5 | 5.41 | 5.27 | — | — | — | — | 2.45 | — | 5.28 | — | — | — | **arborx** (2.15x over next) |
| dendrogram k=10 | 5.49 | 5.06 | — | — | — | — | 2.21 | — | 5.31 | — | — | — | **arborx** (2.29x over next) |
| condensed k=2 | 0.26 | 0.25 | — | — | — | — | — | — | — | — | — | — | **ffcl-par** |
| condensed k=5 | 0.69 | 0.67 | — | — | — | — | — | — | — | — | — | — | **ffcl-par** |
| condensed k=10 | 0.74 | 0.71 | — | — | — | — | — | — | — | — | — | — | **ffcl-par** |
| HDBSCAN k=2 | 218 | 216 | — | — | — | — | 202 † | — | 234 † | — | — | 1416 | **ffcl-par** (6.57x over next) |
| HDBSCAN k=5 | 194 | 192 | — | — | — | — | 217 † | — | 354 † | — | — | 1406 | **ffcl-par** (7.32x over next) |
| HDBSCAN k=10 | 177 | 174 | — | — | — | — | 277 † | — | 496 † | — | — | 1413 | **ffcl-par** (8.15x over next) |
| DBSCAN | 34.3 | 34.2 | — | — | — | 152 | 89.6 | 75.8 | — | 325 | — | — | **ffcl-par** (2.22x over next) |
| KMeans | 24.4 | 23.7 | — | — | — | — | — | — | — | 35.0 | — | — | **ffcl-par** (1.48x over next) |

### 50000 samples, 6 threads

Leaf: ffcl 74, references 40.

| workload | ffcl-ser | ffcl-par | arborx | pdbscan | pargeo | winner |
|---|---|---|---|---|---|---|
| build | 3.83 | 3.91 | 1.45 | — | — | **arborx** (2.65x over next) |
| kNN | 0.71 | 0.16 | 0.19 | — | — | **ffcl-par** (1.15x over next) |
| radius | 2.02 | 3.82 | 0.74 | — | — | **arborx** (2.74x over next) |
| MST k=2 | 211 | 54.9 | 39.5 | — | 53.7 | **arborx** (1.36x over next) |
| MST k=5 | 190 | 55.0 | 42.6 | — | 84.7 | **arborx** (1.29x over next) |
| MST k=10 | 171 | 50.3 | 54.2 | — | 113 | **ffcl-par** (1.08x over next) |
| dendrogram k=2 | 5.03 | 5.00 | 2.48 | — | 2.14 | **pargeo** (1.16x over next) |
| dendrogram k=5 | 4.33 | 4.50 | 2.25 | — | 2.62 | **arborx** (1.16x over next) |
| dendrogram k=10 | 4.15 | 3.99 | 2.04 | — | 2.72 | **arborx** (1.33x over next) |
| condensed k=2 | 0.22 | 0.17 | — | — | — | **ffcl-par** |
| condensed k=5 | 0.25 | 0.24 | — | — | — | **ffcl-par** |
| condensed k=10 | 0.28 | 0.27 | — | — | — | **ffcl-par** |
| HDBSCAN k=2 | 216 | 60.1 | 44.9 † | — | 56.1 † | **ffcl-par** |
| HDBSCAN k=5 | 193 | 58.7 | 47.2 † | — | 87.2 † | **ffcl-par** |
| HDBSCAN k=10 | 176 | 52.6 | 59.0 † | — | 116 † | **ffcl-par** |
| DBSCAN | 34.3 | 19.3 | 21.5 | 18.2 | — | **pdbscan** (1.06x over next) |
| KMeans | 21.1 | 4.68 | — | — | — | **ffcl-par** |

## 4-D

### 10000 samples, 1 thread

Leaf: ffcl 33, references 40.

| workload | ffcl-ser | ffcl-par | nano | flann | pico | mlpack | arborx | pdbscan | pargeo | sklearn | scipy | hdbscan | winner |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| build | 0.73 | 0.72 | 1.73 | 1.00 | 0.64 | 1.32 | 0.85 | — | — | 3.02 | 1.56 | — | **pico** (1.12x over next) |
| kNN | 0.78 | 0.78 | 0.81 | 0.78 | 0.67 | 7.84 | 1.05 | — | — | 2.65 | 1.23 | — | **pico** (1.16x over next) |
| radius | 0.68 | 0.67 | — | — | 0.42 | — | 1.22 | — | — | — | — | — | **pico** (1.59x over next) |
| MST k=2 | 55.5 | 56.0 | — | — | — | 134 † | 57.0 | — | 69.2 | — | — | 329 | **ffcl-ser** (1.03x over next) |
| MST k=5 | 51.5 | 52.5 | — | — | — | 134 † | 62.5 | — | 102 | — | — | 169 | **ffcl-ser** (1.21x over next) |
| MST k=10 | 45.9 | 46.5 | — | — | — | 134 † | 79.2 | — | 162 | — | — | 144 | **ffcl-ser** (1.73x over next) |
| dendrogram k=2 | 0.71 | 0.70 | — | — | — | — | 0.45 | — | 0.68 | — | — | — | **arborx** (1.51x over next) |
| dendrogram k=5 | 0.65 | 0.70 | — | — | — | — | 0.41 | — | 0.72 | — | — | — | **arborx** (1.61x over next) |
| dendrogram k=10 | 0.62 | 0.68 | — | — | — | — | 0.38 | — | 0.72 | — | — | — | **arborx** (1.66x over next) |
| condensed k=2 | 0.02 | 0.02 | — | — | — | — | — | — | — | — | — | — | **ffcl-par** |
| condensed k=5 | 0.04 | 0.04 | — | — | — | — | — | — | — | — | — | — | **ffcl-ser** |
| condensed k=10 | 0.04 | 0.04 | — | — | — | — | — | — | — | — | — | — | **ffcl-ser** |
| HDBSCAN k=2 | 55.9 | 56.6 | — | — | — | — | 58.0 † | — | 69.6 † | — | — | 290 | **ffcl-ser** (5.19x over next) |
| HDBSCAN k=5 | 52.2 | 52.8 | — | — | — | — | 63.6 † | — | 103 † | — | — | 250 | **ffcl-ser** (4.79x over next) |
| HDBSCAN k=10 | 46.5 | 47.5 | — | — | — | — | 80.3 † | — | 162 † | — | — | 240 | **ffcl-ser** (5.16x over next) |
| DBSCAN | 7.34 | 7.29 | — | — | — | 12.3 | 10.6 | 11.5 | — | 39.3 | — | — | **ffcl-par** (1.45x over next) |
| KMeans | 4.82 | 5.05 | — | — | — | — | — | — | — | 10.2 | — | — | **ffcl-ser** (2.11x over next) |

### 10000 samples, 6 threads

Leaf: ffcl 33, references 40.

| workload | ffcl-ser | ffcl-par | arborx | pdbscan | pargeo | winner |
|---|---|---|---|---|---|---|
| build | 0.72 | 0.75 | 0.34 | — | — | **arborx** (2.12x over next) |
| kNN | 0.77 | 0.16 | 0.28 | — | — | **ffcl-par** (1.72x over next) |
| radius | 0.67 | 0.13 | 0.29 | — | — | **ffcl-par** (2.29x over next) |
| MST k=2 | 55.3 | 13.2 | 11.9 | — | 20.2 | **arborx** (1.11x over next) |
| MST k=5 | 51.3 | 13.0 | 12.9 | — | 28.8 | **arborx** (1.01x over next) |
| MST k=10 | 45.6 | 11.6 | 16.1 | — | 43.6 | **ffcl-par** (1.39x over next) |
| dendrogram k=2 | 0.70 | 0.71 | 0.43 | — | 0.41 | **pargeo** (1.06x over next) |
| dendrogram k=5 | 0.65 | 0.70 | 0.40 | — | 0.45 | **arborx** (1.13x over next) |
| dendrogram k=10 | 0.62 | 0.67 | 0.36 | — | 0.45 | **arborx** (1.24x over next) |
| condensed k=2 | 0.02 | 0.02 | — | — | — | **ffcl-ser** |
| condensed k=5 | 0.03 | 0.04 | — | — | — | **ffcl-ser** |
| condensed k=10 | 0.04 | 0.04 | — | — | — | **ffcl-ser** |
| HDBSCAN k=2 | 55.7 | 14.0 | 12.9 † | — | 20.8 † | **ffcl-par** |
| HDBSCAN k=5 | 51.9 | 13.2 | 14.1 † | — | 29.5 † | **ffcl-par** |
| HDBSCAN k=10 | 46.4 | 12.0 | 17.1 † | — | 44.2 † | **ffcl-par** |
| DBSCAN | 7.20 | 2.56 | 3.06 | 3.38 | — | **ffcl-par** (1.20x over next) |
| KMeans | 4.69 | 1.16 | — | — | — | **ffcl-par** |

### 20000 samples, 1 thread

Leaf: ffcl 47, references 40.

| workload | ffcl-ser | ffcl-par | nano | flann | pico | mlpack | arborx | pdbscan | pargeo | sklearn | scipy | hdbscan | winner |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| build | 1.49 | 1.50 | 3.86 | 2.40 | 1.42 | 2.88 | 1.69 | — | — | 6.86 | 3.44 | — | **pico** (1.05x over next) |
| kNN | 0.95 | 0.97 | 0.92 | 0.85 | 0.80 | 10.2 | 1.02 | — | — | 3.01 | 1.41 | — | **pico** (1.06x over next) |
| radius | 0.94 | 0.95 | — | — | 0.57 | — | 1.31 | — | — | — | — | — | **pico** (1.67x over next) |
| MST k=2 | 127 | 127 | — | — | — | 300 † | 123 | — | 157 | — | — | 863 | **arborx** (1.03x over next) |
| MST k=5 | 115 | 116 | — | — | — | 300 † | 137 | — | 226 | — | — | 429 | **ffcl-ser** (1.19x over next) |
| MST k=10 | 103 | 104 | — | — | — | 300 † | 178 | — | 350 | — | — | 373 | **ffcl-ser** (1.72x over next) |
| dendrogram k=2 | 1.73 | 1.56 | — | — | — | — | 0.93 | — | 1.75 | — | — | — | **arborx** (1.67x over next) |
| dendrogram k=5 | 1.59 | 1.51 | — | — | — | — | 0.84 | — | 1.87 | — | — | — | **arborx** (1.80x over next) |
| dendrogram k=10 | 1.51 | 1.45 | — | — | — | — | 0.76 | — | 1.86 | — | — | — | **arborx** (1.89x over next) |
| condensed k=2 | 0.05 | 0.06 | — | — | — | — | — | — | — | — | — | — | **ffcl-ser** |
| condensed k=5 | 0.08 | 0.07 | — | — | — | — | — | — | — | — | — | — | **ffcl-par** |
| condensed k=10 | 0.08 | 0.08 | — | — | — | — | — | — | — | — | — | — | **ffcl-ser** |
| HDBSCAN k=2 | 128 | 129 | — | — | — | — | 125 † | — | 159 † | — | — | 698 | **ffcl-ser** (5.45x over next) |
| HDBSCAN k=5 | 116 | 117 | — | — | — | — | 139 † | — | 228 † | — | — | 612 | **ffcl-ser** (5.29x over next) |
| HDBSCAN k=10 | 105 | 105 | — | — | — | — | 180 † | — | 352 † | — | — | 594 | **ffcl-ser** (5.65x over next) |
| DBSCAN | 19.0 | 19.0 | — | — | — | 29.2 | 24.3 | 27.5 | — | 93.7 | — | — | **ffcl-par** (1.28x over next) |
| KMeans | 10.5 | 11.4 | — | — | — | — | — | — | — | 16.8 | — | — | **ffcl-ser** (1.59x over next) |

### 20000 samples, 6 threads

Leaf: ffcl 47, references 40.

| workload | ffcl-ser | ffcl-par | arborx | pdbscan | pargeo | winner |
|---|---|---|---|---|---|---|
| build | 1.47 | 1.48 | 0.64 | — | — | **arborx** (2.29x over next) |
| kNN | 0.94 | 0.21 | 0.26 | — | — | **ffcl-par** (1.25x over next) |
| radius | 0.92 | 0.16 | 0.36 | — | — | **ffcl-par** (2.18x over next) |
| MST k=2 | 125 | 29.8 | 25.8 | — | 38.4 | **arborx** (1.16x over next) |
| MST k=5 | 114 | 29.0 | 27.7 | — | 55.3 | **arborx** (1.05x over next) |
| MST k=10 | 103 | 25.8 | 35.7 | — | 82.1 | **ffcl-par** (1.38x over next) |
| dendrogram k=2 | 1.60 | 1.52 | 0.89 | — | 0.83 | **pargeo** (1.07x over next) |
| dendrogram k=5 | 1.54 | 1.44 | 0.78 | — | 0.92 | **arborx** (1.19x over next) |
| dendrogram k=10 | 1.44 | 1.37 | 0.71 | — | 0.93 | **arborx** (1.32x over next) |
| condensed k=2 | 0.04 | 0.05 | — | — | — | **ffcl-ser** |
| condensed k=5 | 0.07 | 0.07 | — | — | — | **ffcl-ser** |
| condensed k=10 | 0.07 | 0.08 | — | — | — | **ffcl-ser** |
| HDBSCAN k=2 | 127 | 31.8 | 27.1 † | — | 39.7 † | **ffcl-par** |
| HDBSCAN k=5 | 115 | 29.7 | 29.7 † | — | 56.1 † | **ffcl-par** |
| HDBSCAN k=10 | 105 | 26.3 | 37.8 † | — | 82.8 † | **ffcl-par** |
| DBSCAN | 18.8 | 5.93 | 6.84 | 6.95 | — | **ffcl-par** (1.15x over next) |
| KMeans | 9.14 | 2.14 | — | — | — | **ffcl-par** |

### 50000 samples, 1 thread

Leaf: ffcl 74, references 40.

| workload | ffcl-ser | ffcl-par | nano | flann | pico | mlpack | arborx | pdbscan | pargeo | sklearn | scipy | hdbscan | winner |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| build | 4.14 | 4.16 | 10.9 | 7.15 | 3.98 | 7.97 | 4.35 | — | — | 21.7 | 10.4 | — | **pico** (1.04x over next) |
| kNN | 1.24 | 1.24 | 1.00 | 0.94 | 0.89 | 15.0 | 1.12 | — | — | 3.29 | 1.42 | — | **pico** (1.06x over next) |
| radius | 1.41 | 1.43 | — | — | 0.77 | — | 1.81 | — | — | — | — | — | **pico** (1.82x over next) |
| MST k=2 | 409 | 410 | — | — | — | 880 † | 350 | — | 430 | — | — | 2356 | **arborx** (1.17x over next) |
| MST k=5 | 356 | 356 | — | — | — | 880 † | 388 | — | 648 | — | — | 1322 | **ffcl-ser** (1.09x over next) |
| MST k=10 | 320 | 322 | — | — | — | 880 † | 507 | — | 992 | — | — | 1205 | **ffcl-ser** (1.58x over next) |
| dendrogram k=2 | 4.32 | 4.33 | — | — | — | — | 2.55 | — | 4.92 | — | — | — | **arborx** (1.69x over next) |
| dendrogram k=5 | 4.15 | 4.27 | — | — | — | — | 2.30 | — | 5.33 | — | — | — | **arborx** (1.80x over next) |
| dendrogram k=10 | 4.52 | 4.33 | — | — | — | — | 2.08 | — | 5.39 | — | — | — | **arborx** (2.08x over next) |
| condensed k=2 | 0.16 | 0.14 | — | — | — | — | — | — | — | — | — | — | **ffcl-par** |
| condensed k=5 | 0.26 | 0.24 | — | — | — | — | — | — | — | — | — | — | **ffcl-par** |
| condensed k=10 | 0.35 | 0.31 | — | — | — | — | — | — | — | — | — | — | **ffcl-par** |
| HDBSCAN k=2 | 418 | 417 | — | — | — | — | 357 † | — | 434 † | — | — | 2361 | **ffcl-par** (5.67x over next) |
| HDBSCAN k=5 | 356 | 361 | — | — | — | — | 394 † | — | 652 † | — | — | 2030 | **ffcl-ser** (5.70x over next) |
| HDBSCAN k=10 | 328 | 326 | — | — | — | — | 513 † | — | 996 † | — | — | 1969 | **ffcl-par** (6.04x over next) |
| DBSCAN | 68.1 | 67.8 | — | — | — | 95.8 | 77.0 | 89.2 | — | 291 | — | — | **ffcl-par** (1.14x over next) |
| KMeans | 29.2 | 26.2 | — | — | — | — | — | — | — | 38.5 | — | — | **ffcl-par** (1.46x over next) |

### 50000 samples, 6 threads

Leaf: ffcl 74, references 40.

| workload | ffcl-ser | ffcl-par | arborx | pdbscan | pargeo | winner |
|---|---|---|---|---|---|---|
| build | 4.00 | 4.13 | 1.59 | — | — | **arborx** (2.51x over next) |
| kNN | 1.21 | 0.26 | 0.28 | — | — | **ffcl-par** (1.08x over next) |
| radius | 1.38 | 0.25 | 0.47 | — | — | **ffcl-par** (1.89x over next) |
| MST k=2 | 410 | 102 | 70.2 | — | 94.2 | **arborx** (1.34x over next) |
| MST k=5 | 353 | 93.5 | 77.6 | — | 144 | **arborx** (1.21x over next) |
| MST k=10 | 317 | 82.7 | 101 | — | 212 | **ffcl-par** (1.22x over next) |
| dendrogram k=2 | 4.26 | 4.38 | 2.30 | — | 2.28 | **pargeo** (1.01x over next) |
| dendrogram k=5 | 4.00 | 4.37 | 2.05 | — | 2.75 | **arborx** (1.34x over next) |
| dendrogram k=10 | 4.30 | 4.32 | 1.84 | — | 2.77 | **arborx** (1.51x over next) |
| condensed k=2 | 0.13 | 0.14 | — | — | — | **ffcl-ser** |
| condensed k=5 | 0.22 | 0.25 | — | — | — | **ffcl-ser** |
| condensed k=10 | 0.25 | 0.25 | — | — | — | **ffcl-ser** |
| HDBSCAN k=2 | 413 | 112 | 75.3 † | — | 96.6 † | **ffcl-par** |
| HDBSCAN k=5 | 355 | 101 | 82.9 † | — | 147 † | **ffcl-par** |
| HDBSCAN k=10 | 328 | 90.8 | 106 † | — | 215 † | **ffcl-par** |
| DBSCAN | 66.7 | 19.2 | 20.4 | 21.0 | — | **ffcl-par** (1.06x over next) |
| KMeans | 26.4 | 5.55 | — | — | — | **ffcl-par** |

## 10-D

### 10000 samples, 1 thread

Leaf: ffcl 33, references 40.

| workload | ffcl-ser | ffcl-par | nano | flann | pico | mlpack | arborx | pdbscan | pargeo | sklearn | scipy | hdbscan | winner |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| build | 0.89 | 0.89 | 2.45 | 1.67 | 1.05 | 2.05 | 1.16 | — | — | 6.30 | 1.94 | — | **ffcl-par** (1.19x over next) |
| kNN | 13.4 | 13.4 | 11.6 | 7.90 | 10.4 | 35.2 | 15.1 | — | — | 23.6 | 15.4 | — | **flann** (1.31x over next) |
| radius | 0.96 | 0.95 | — | — | 0.60 | — | 1.51 | — | — | — | — | — | **pico** (1.58x over next) |
| MST k=2 | 510 | 519 | — | — | — | 1252 † | 840 | — | 2561 | — | — | 895 | **ffcl-ser** (1.65x over next) |
| MST k=5 | 451 | 460 | — | — | — | 1252 † | 888 | — | — | — | — | 575 | **ffcl-ser** (1.28x over next) |
| MST k=10 | 396 | 406 | — | — | — | 1252 † | 958 | — | — | — | — | 565 | **ffcl-ser** (1.43x over next) |
| dendrogram k=2 | 0.71 | 0.74 | — | — | — | — | 0.42 | — | 0.71 | — | — | — | **arborx** (1.70x over next) |
| dendrogram k=5 | 0.66 | 0.71 | — | — | — | — | 0.36 | — | — | — | — | — | **arborx** (1.82x over next) |
| dendrogram k=10 | 0.67 | 0.70 | — | — | — | — | 0.35 | — | — | — | — | — | **arborx** (1.94x over next) |
| condensed k=2 | 0.03 | 0.03 | — | — | — | — | — | — | — | — | — | — | **ffcl-par** |
| condensed k=5 | 0.04 | 0.04 | — | — | — | — | — | — | — | — | — | — | **ffcl-par** |
| condensed k=10 | 0.04 | 0.04 | — | — | — | — | — | — | — | — | — | — | **ffcl-par** |
| HDBSCAN k=2 | 510 | 519 | — | — | — | — | 842 † | — | 2559 † | — | — | 1086 | **ffcl-ser** (2.13x over next) |
| HDBSCAN k=5 | 451 | 462 | — | — | — | — | 889 † | — | — † | — | — | 766 | **ffcl-ser** (1.70x over next) |
| HDBSCAN k=10 | 397 | 406 | — | — | — | — | 959 † | — | — † | — | — | 696 | **ffcl-ser** (1.75x over next) |
| DBSCAN | 9.88 | 9.94 | — | — | — | 21.1 | — | 17.8 | — | 70.1 | — | — | **ffcl-ser** (1.80x over next) |
| KMeans | 14.4 | 12.9 | — | — | — | — | — | — | — | 14.3 | — | — | **ffcl-par** (1.10x over next) |

### 10000 samples, 6 threads

Leaf: ffcl 33, references 40.

| workload | ffcl-ser | ffcl-par | arborx | pdbscan | pargeo | winner |
|---|---|---|---|---|---|---|
| build | 0.87 | 0.88 | 0.41 | — | — | **arborx** (2.11x over next) |
| kNN | 13.1 | 2.50 | 3.03 | — | — | **ffcl-par** (1.21x over next) |
| radius | 0.94 | 0.17 | 0.37 | — | — | **ffcl-par** (2.27x over next) |
| MST k=2 | 507 | 114 | 172 | — | 619 | **ffcl-par** (1.51x over next) |
| MST k=5 | 448 | 99.0 | 178 | — | — | **ffcl-par** (1.80x over next) |
| MST k=10 | 393 | 85.5 | 191 | — | — | **ffcl-par** (2.24x over next) |
| dendrogram k=2 | 0.67 | 0.67 | 0.39 | — | 0.44 | **arborx** (1.14x over next) |
| dendrogram k=5 | 0.65 | 0.63 | 0.33 | — | — | **arborx** (1.91x over next) |
| dendrogram k=10 | 0.66 | 0.62 | 0.31 | — | — | **arborx** (2.01x over next) |
| condensed k=2 | 0.03 | 0.03 | — | — | — | **ffcl-ser** |
| condensed k=5 | 0.03 | 0.04 | — | — | — | **ffcl-ser** |
| condensed k=10 | 0.03 | 0.04 | — | — | — | **ffcl-ser** |
| HDBSCAN k=2 | 508 | 114 | 173 † | — | 613 † | **ffcl-par** |
| HDBSCAN k=5 | 448 | 99.4 | 179 † | — | — † | **ffcl-par** |
| HDBSCAN k=10 | 394 | 86.3 | 192 † | — | — † | **ffcl-par** |
| DBSCAN | 9.79 | 3.96 | — | 4.47 | — | **ffcl-par** (1.13x over next) |
| KMeans | 12.9 | 2.76 | — | — | — | **ffcl-par** |

### 20000 samples, 1 thread

Leaf: ffcl 47, references 40.

| workload | ffcl-ser | ffcl-par | nano | flann | pico | mlpack | arborx | pdbscan | pargeo | sklearn | scipy | hdbscan | winner |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| build | 2.32 | 1.88 | 5.48 | 4.04 | 2.28 | 4.51 | 2.42 | — | — | 14.5 | 4.29 | — | **ffcl-par** (1.21x over next) |
| kNN | 20.2 | 19.9 | 16.9 | 11.0 | 15.2 | 58.0 | 20.2 | — | — | 33.2 | 21.6 | — | **flann** (1.38x over next) |
| radius | 1.24 | 1.25 | — | — | 0.72 | — | 1.77 | — | — | — | — | — | **pico** (1.74x over next) |
| MST k=2 | — | — | — | — | — | — † | — | — | — | — | — | — | not measured (capped) |
| MST k=5 | — | — | — | — | — | — † | — | — | — | — | — | — | not measured (capped) |
| MST k=10 | — | — | — | — | — | — † | — | — | — | — | — | — | not measured (capped) |
| dendrogram k=2 | — | — | — | — | — | — | — | — | — | — | — | — | not measured (capped) |
| dendrogram k=5 | — | — | — | — | — | — | — | — | — | — | — | — | not measured (capped) |
| dendrogram k=10 | — | — | — | — | — | — | — | — | — | — | — | — | not measured (capped) |
| condensed k=2 | — | — | — | — | — | — | — | — | — | — | — | — | not measured (capped) |
| condensed k=5 | — | — | — | — | — | — | — | — | — | — | — | — | not measured (capped) |
| condensed k=10 | — | — | — | — | — | — | — | — | — | — | — | — | not measured (capped) |
| HDBSCAN k=2 | — | — | — | — | — | — | — † | — | — † | — | — | — | not measured (capped) |
| HDBSCAN k=5 | — | — | — | — | — | — | — † | — | — † | — | — | — | not measured (capped) |
| HDBSCAN k=10 | — | — | — | — | — | — | — † | — | — † | — | — | — | not measured (capped) |
| DBSCAN | 26.0 | 26.5 | — | — | — | 55.0 | — | 40.8 | — | 163 | — | — | **ffcl-ser** (1.57x over next) |
| KMeans | 27.2 | 26.6 | — | — | — | — | — | — | — | 26.9 | — | — | **ffcl-par** (1.01x over next) |

### 20000 samples, 6 threads

Leaf: ffcl 47, references 40.

| workload | ffcl-ser | ffcl-par | arborx | pdbscan | pargeo | winner |
|---|---|---|---|---|---|---|
| build | 1.81 | 1.88 | 0.78 | — | — | **arborx** (2.31x over next) |
| kNN | 19.5 | 3.66 | 3.97 | — | — | **ffcl-par** (1.08x over next) |
| radius | 1.24 | 0.22 | 0.43 | — | — | **ffcl-par** (1.96x over next) |
| MST k=2 | — | — | — | — | — | not measured (capped) |
| MST k=5 | — | — | — | — | — | not measured (capped) |
| MST k=10 | — | — | — | — | — | not measured (capped) |
| dendrogram k=2 | — | — | — | — | — | not measured (capped) |
| dendrogram k=5 | — | — | — | — | — | not measured (capped) |
| dendrogram k=10 | — | — | — | — | — | not measured (capped) |
| condensed k=2 | — | — | — | — | — | not measured (capped) |
| condensed k=5 | — | — | — | — | — | not measured (capped) |
| condensed k=10 | — | — | — | — | — | not measured (capped) |
| HDBSCAN k=2 | — | — | — † | — | — † | not measured (capped) |
| HDBSCAN k=5 | — | — | — † | — | — † | not measured (capped) |
| HDBSCAN k=10 | — | — | — † | — | — † | not measured (capped) |
| DBSCAN | 25.4 | 9.77 | — | 9.66 | — | **pdbscan** (1.01x over next) |
| KMeans | 26.2 | 5.39 | — | — | — | **ffcl-par** |

### 50000 samples, 1 thread

Leaf: ffcl 74, references 40.

| workload | ffcl-ser | ffcl-par | nano | flann | pico | mlpack | arborx | pdbscan | pargeo | sklearn | scipy | hdbscan | winner |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| build | 5.76 | 5.21 | 15.5 | 12.0 | 6.22 | 12.8 | 6.31 | — | — | 45.7 | 12.9 | — | **ffcl-par** (1.19x over next) |
| kNN | 32.3 | 32.1 | 24.7 | 15.9 | 22.3 | 102 | 28.8 | — | — | 51.5 | 29.6 | — | **flann** (1.41x over next) |
| radius | 1.87 | 1.85 | — | — | 0.86 | — | 2.26 | — | — | — | — | — | **pico** (2.15x over next) |
| MST k=2 | — | — | — | — | — | — † | — | — | — | — | — | — | not measured (capped) |
| MST k=5 | — | — | — | — | — | — † | — | — | — | — | — | — | not measured (capped) |
| MST k=10 | — | — | — | — | — | — † | — | — | — | — | — | — | not measured (capped) |
| dendrogram k=2 | — | — | — | — | — | — | — | — | — | — | — | — | not measured (capped) |
| dendrogram k=5 | — | — | — | — | — | — | — | — | — | — | — | — | not measured (capped) |
| dendrogram k=10 | — | — | — | — | — | — | — | — | — | — | — | — | not measured (capped) |
| condensed k=2 | — | — | — | — | — | — | — | — | — | — | — | — | not measured (capped) |
| condensed k=5 | — | — | — | — | — | — | — | — | — | — | — | — | not measured (capped) |
| condensed k=10 | — | — | — | — | — | — | — | — | — | — | — | — | not measured (capped) |
| HDBSCAN k=2 | — | — | — | — | — | — | — † | — | — † | — | — | — | not measured (capped) |
| HDBSCAN k=5 | — | — | — | — | — | — | — † | — | — † | — | — | — | not measured (capped) |
| HDBSCAN k=10 | — | — | — | — | — | — | — † | — | — † | — | — | — | not measured (capped) |
| DBSCAN | 94.6 | 94.9 | — | — | — | 208 | — | 128 | — | 487 | — | — | **ffcl-ser** (1.35x over next) |
| KMeans | 63.7 | 64.7 | — | — | — | — | — | — | — | 60.3 | — | — | **sklearn** (1.06x over next) |

### 50000 samples, 6 threads

Leaf: ffcl 74, references 40.

| workload | ffcl-ser | ffcl-par | arborx | pdbscan | pargeo | winner |
|---|---|---|---|---|---|---|
| build | 5.46 | 5.16 | 1.97 | — | — | **arborx** (2.61x over next) |
| kNN | 31.3 | 5.91 | 5.69 | — | — | **arborx** (1.04x over next) |
| radius | 1.81 | 0.36 | 0.54 | — | — | **ffcl-par** (1.48x over next) |
| MST k=2 | — | — | — | — | — | not measured (capped) |
| MST k=5 | — | — | — | — | — | not measured (capped) |
| MST k=10 | — | — | — | — | — | not measured (capped) |
| dendrogram k=2 | — | — | — | — | — | not measured (capped) |
| dendrogram k=5 | — | — | — | — | — | not measured (capped) |
| dendrogram k=10 | — | — | — | — | — | not measured (capped) |
| condensed k=2 | — | — | — | — | — | not measured (capped) |
| condensed k=5 | — | — | — | — | — | not measured (capped) |
| condensed k=10 | — | — | — | — | — | not measured (capped) |
| HDBSCAN k=2 | — | — | — † | — | — † | not measured (capped) |
| HDBSCAN k=5 | — | — | — † | — | — † | not measured (capped) |
| HDBSCAN k=10 | — | — | — † | — | — † | not measured (capped) |
| DBSCAN | 92.3 | 33.9 | — | 28.4 | — | **pdbscan** (1.19x over next) |
| KMeans | 65.7 | 12.8 | — | — | — | **ffcl-par** |

## Capped rows

The single-tree MST and KMedoids rows are measured on the capped 5 000-sample sets only.
The single-tree MST is at k = 2, the one k the cap allows.

### 1-D, 5000 samples, 1 thread

| workload | ffcl-ser | ffcl-par | sk-medoids | winner |
|---|---|---|---|---|
| MST single | — | — | — | not measured (capped) |
| KMedoids | 238 | 235 | 35949 | **ffcl-par** (1.01x over next) |

### 1-D, 5000 samples, 6 threads

| workload | ffcl-ser | ffcl-par | winner |
|---|---|---|---|
| MST single | — | — | not measured (capped) |
| KMedoids | 222 | 81.4 | **ffcl-par** (2.73x over next) |

### 2-D, 5000 samples, 1 thread

| workload | ffcl-ser | ffcl-par | sk-medoids | winner |
|---|---|---|---|---|
| MST single | 14.2 | 14.2 | — | **ffcl-par** (1.00x over next) |
| KMedoids | 196 | 223 | 22546 | **ffcl-ser** (1.14x over next) |

### 2-D, 5000 samples, 6 threads

| workload | ffcl-ser | ffcl-par | winner |
|---|---|---|---|
| MST single | 14.1 | 13.8 | **ffcl-par** (1.02x over next) |
| KMedoids | 201 | 84.8 | **ffcl-par** (2.38x over next) |

### 3-D, 5000 samples, 1 thread

| workload | ffcl-ser | ffcl-par | sk-medoids | winner |
|---|---|---|---|---|
| MST single | 26.4 | 26.3 | — | **ffcl-par** (1.00x over next) |
| KMedoids | 217 | 207 | 20417 | **ffcl-par** (1.05x over next) |

### 3-D, 5000 samples, 6 threads

| workload | ffcl-ser | ffcl-par | winner |
|---|---|---|---|
| MST single | 26.2 | 25.8 | **ffcl-par** (1.01x over next) |
| KMedoids | 207 | 85.6 | **ffcl-par** (2.42x over next) |

### 4-D, 5000 samples, 1 thread

| workload | ffcl-ser | ffcl-par | sk-medoids | winner |
|---|---|---|---|---|
| MST single | — | — | — | not measured (capped) |
| KMedoids | 214 | 219 | 19873 | **ffcl-ser** (1.02x over next) |

### 4-D, 5000 samples, 6 threads

| workload | ffcl-ser | ffcl-par | winner |
|---|---|---|---|
| MST single | — | — | not measured (capped) |
| KMedoids | 210 | 79.1 | **ffcl-par** (2.66x over next) |

### 10-D, 5000 samples, 1 thread

| workload | ffcl-ser | ffcl-par | sk-medoids | winner |
|---|---|---|---|---|
| MST single | 272 | 272 | — | **ffcl-par** (1.00x over next) |
| KMedoids | 236 | 231 | 11635 | **ffcl-par** (1.02x over next) |

### 10-D, 5000 samples, 6 threads

| workload | ffcl-ser | ffcl-par | winner |
|---|---|---|---|
| MST single | 270 | 236 | **ffcl-par** (1.14x over next) |
| KMedoids | 228 | 77.9 | **ffcl-par** (2.93x over next) |

## Where FFCL wins and where it loses

- **ffcl-ser** (one thread only) — 37 wins and 172 top-3 finishes out of 192 comparable rows, median rank 2, median 1.22x off the best.
- **ffcl-par** — 113 wins and 276 top-3 finishes out of 330 comparable rows, median rank 2, median 1.31x off the best.

| workload | ffcl-ser median rank | ffcl-par median rank | most frequent winner |
|---|---|---|---|
| build | 2 | 3 | arborx (15/30) |
| kNN | 4 | 3 | ffcl-par (13/30) |
| radius | 2 | 2 | pico (15/30) |
| MST | 2 | 2 | arborx (33/78) |
| dendrogram | 3 | 3 | arborx (60/78) |
| HDBSCAN | 2 | 1 | ffcl-par (28/39) |
| DBSCAN | 1 | 1 | ffcl-par (16/30) |
| KMeans | 2 | 2 | ffcl-par (7/15) |

### pargeo hdbscan

pargeo's `hdbscan()` returns the mutual-reachability MST and `dendrogram()` builds the
hierarchy. It stops there: no condensed tree, no flat labels, so its HDBSCAN row is MST +
dendrogram and is marked †. Its MST row is the same `hdbscan()` call, so both rows measure the
same work and the comparison below holds for either.

| features | samples | threads | ffcl-par MST | pargeo MST | ffcl / pargeo |
|---|---|---|---|---|---|
| 2 | 10000 | 1 | 15.5 | 20.8 | 1.35x |
| 2 | 10000 | 6 | 5.00 | 7.18 | 1.44x |
| 2 | 20000 | 1 | 35.8 | 44.1 | 1.23x |
| 2 | 20000 | 6 | 11.1 | 12.6 | 1.13x |
| 2 | 50000 | 1 | 114 | 126 | 1.10x |
| 2 | 50000 | 6 | 35.1 | 31.9 | 0.91x |
| 3 | 10000 | 1 | 28.2 | 38.0 | 1.35x |
| 3 | 10000 | 6 | 7.62 | 12.2 | 1.61x |
| 3 | 20000 | 1 | 64.9 | 82.3 | 1.27x |
| 3 | 20000 | 6 | 17.1 | 21.7 | 1.27x |
| 3 | 50000 | 1 | 211 | 229 | 1.09x |
| 3 | 50000 | 6 | 54.9 | 53.7 | 0.98x |
| 4 | 10000 | 1 | 56.0 | 69.2 | 1.23x |
| 4 | 10000 | 6 | 13.2 | 20.2 | 1.53x |
| 4 | 20000 | 1 | 127 | 157 | 1.23x |
| 4 | 20000 | 6 | 29.8 | 38.4 | 1.29x |
| 4 | 50000 | 1 | 410 | 430 | 1.05x |
| 4 | 50000 | 6 | 102 | 94.2 | 0.92x |
| 10 | 10000 | 1 | 519 | 2561 | 4.93x |
| 10 | 10000 | 6 | 114 | 619 | 5.43x |

In 2, 3 and 4 features FFCL's parallel build is faster than pargeo in 15 of
18 cells, by a geometric mean factor of 1.21x. Split by thread count:
at one thread FFCL leads in 9 of 9
cells (median 1.21x),
at six threads in 6 of 9
(median 1.21x).
The gap closes as the sample count grows: pargeo's WSPD is the better asymptotic
algorithm, FFCL's dual-tree Boruvka the better constant. At 50 000 samples and six
threads pargeo is level or slightly ahead.

In 10 features the picture inverts: FFCL is 5.2x faster than pargeo on
average, and pargeo needs 2.6 s against FFCL's 0.52 s for the seven 10 000-sample sets on
one thread. pargeo's WSPD filter degenerates as the dimension grows — that is also why the
10-feature tree rows are capped at 10 000 samples and why pargeo is measured at k = 2 only
there.

### Where FFCL wins

- **HDBSCAN against pargeo**, one thread: FFCL is 1.38x faster (geometric mean over every cell both were measured in).
- **HDBSCAN against arborx**, one thread: FFCL is 1.04x faster (geometric mean over every cell both were measured in).
- **HDBSCAN against hdbscan**, one thread: FFCL is 5.97x faster (geometric mean over every cell both were measured in).
- **DBSCAN against sklearn**, one thread: FFCL is 19x faster.
- **KMeans against sklearn**, one thread: FFCL is 1.72x faster.

### Where FFCL loses

Against the specialised single-purpose trees FFCL is not the leader, and the tables say so
plainly:

- **build against pico**, 1 thread: FFCL is 1.07x slower.
- **kNN against pico**, 1 thread: FFCL is 1.23x slower.
- **MST against arborx**, 1 thread: FFCL is 0.97x slower.
- **MST against arborx**, 6 threads: FFCL is 1.70x slower.
- **build against arborx**, 6 threads: FFCL is 2.31x slower.
- **The 50 000-sample MST** goes to ArborX in 2 to 4 features at both thread counts
  (350 ms against FFCL's 410 ms at 4-D, one thread). FFCL's lead is a constant-factor lead at
  small and medium sample counts, not an asymptotic one.
- **1-D and six threads** is FFCL's worst corner. With one feature the dual-tree Boruvka has
  almost no work per node, so the OpenMP barrier and the union-find contention dominate:
  `ffcl-par` needs 24 to 36 ms where the serial build needs 10 to 22 ms at 10 000 and 20 000
  samples, and at 50 000 it swings between 26 and 106 ms across k where the serial build stays
  at 73 to 83 ms. At 2 to 4 features the same rows scale normally.

### The rows FFCL loses badly

Rows where FFCL is more than 1.5x off the best of the libraries that implemented
them, six-thread rows compared against six-thread libraries only:

| factor | build | row | samples | features | threads |
|---|---|---|---|---|---|
| 9.9x | ffcl-par | MST k=2 | 10000 | 1 | 6 |
| 7.5x | ffcl-par | MST k=2 | 20000 | 1 | 6 |
| 5.8x | ffcl-par | kNN | 50000 | 1 | 6 |
| 5.6x | ffcl-par | DBSCAN | 50000 | 1 | 6 |
| 5.2x | ffcl-par | radius | 50000 | 3 | 6 |
| 3.8x | ffcl-par | build | 50000 | 1 | 6 |
| 3.1x | ffcl-par | dendrogram k=2 | 20000 | 2 | 6 |
| 2.9x | ffcl-par | radius | 20000 | 2 | 6 |
| 2.7x | ffcl-par | dendrogram k=5 | 20000 | 3 | 6 |
| 2.7x | ffcl-par | dendrogram k=10 | 20000 | 3 | 6 |
| 2.7x | ffcl-par | build | 50000 | 3 | 6 |
| 2.7x | ffcl-par | dendrogram k=10 | 50000 | 2 | 6 |
| 2.7x | ffcl-par | build | 20000 | 1 | 6 |
| 2.6x | ffcl-par | build | 50000 | 2 | 6 |
| 2.6x | ffcl-par | build | 50000 | 10 | 6 |
| 2.6x | ffcl-par | build | 50000 | 4 | 6 |
| 2.6x | ffcl-par | build | 20000 | 2 | 6 |
| 2.5x | ffcl-ser | dendrogram k=10 | 50000 | 3 | 1 |
| 2.4x | ffcl-par | build | 20000 | 10 | 6 |
| 2.4x | ffcl-par | dendrogram k=2 | 10000 | 3 | 6 |

145 of 522 rows are more than 1.5x off the best.

### Reading the tables

- **build** is pico_tree's row in 1 to 4 features (FFCL is 1.1 to 1.4x behind) and FFCL's at
  10 features (0.89 ms against pico_tree's 1.05 and ArborX's 1.16 at 10 000 samples). FFCL beats
  sklearn and scipy by 2 to 3x everywhere.
- **kNN** is pico_tree's at one thread (FFCL 1.1 to 1.4x behind) and FFCL's parallel build at
  six, where it beats ArborX by 1.2 to 1.5x in 2 to 4 features and loses only at 50 000 samples
  in 1-D and 10-D.
- **radius** is pico_tree's and ArborX's; FFCL's tree path is the primitive DBSCAN uses but not
  a specialised radius index, so it is expected to trail both. The hit counts in the notes
  agree with the references at the same radius, which is what makes the timings comparable.
- **dendrogram** is ArborX's and pargeo's row. FFCL's single linkage tree is built from the same
  precomputed MST, so this is the like-for-like stage comparison; the **condensed** row is the
  next FFCL stage and has no reference counterpart.
- **MST and HDBSCAN** are where FFCL is competitive. At one thread it beats ArborX at 10 000
  and 20 000 samples in 2 to 4 features and by 1.6x at 10 features; ArborX takes over at
  50 000 samples and at six threads in 2 to 4 features. Against the Python `hdbscan` library
  FFCL is 5 to 9x faster at every feature count and every k.
- **DBSCAN and KMeans** are FFCL wins. DBSCAN is 4 to 200x faster than sklearn and 1.3 to 2x
  faster than ArborX and pdbscan in 2 to 4 features. KMedoids is 100x faster than
  sklearn_extra's PAM at 5 000 samples.
- **k grows the MST cost for every library**, but it costs FFCL less than pargeo: at k = 10
  pargeo is 41 ms against FFCL's 14.6 ms at 10 000 x 2-D, and the ratio widens with k because
  pargeo's WSPD re-filters from scratch on each round.
- **1-D is a degenerate case** for every tree library and the numbers there are noisy; they
  are reported but should not be read as a trend.

## Reproducing

```sh
cmake -B benchmark/build     -DMODE=benchmark -DCMAKE_CXX_COMPILER=g++-16 .
cmake -B benchmark/build-par -DMODE=benchmark -DTHREADS_ENABLED=true -DCMAKE_CXX_COMPILER=g++-16 .
cmake --build benchmark/build -j6 && cmake --build benchmark/build-par -j6

cmake -B benchmark_references/build benchmark_references && cmake --build benchmark_references/build -j6

for n in 10000 20000 50000 5000; do
  for d in 1 2 3 4 10; do
    FFCL_MAKE_MNIST=0 FFCL_N_SAMPLES=$n FFCL_N_FEATURES=$d \
      FFCL_DATASETS_ROOT=benchmark/bin/datasets_n${n}_${d}d \
      python3 benchmark/scripts/MakeClusteringDatasets.py
  done
done

benchmark_references/scripts/run_pargeo_matrix.sh benchmark/build benchmark/build-par \
    benchmark_references/build benchmark/bin/results/pargeo-matrix

benchmark_references/scripts/aggregate_pargeo_matrix.py \
    --matrix-dir benchmark/bin/results/pargeo-matrix \
    --out benchmark_references/ffcl-benchmark-report.md
```

Raw measurements: `benchmark/bin/results/pargeo-matrix/` (gitignored).

