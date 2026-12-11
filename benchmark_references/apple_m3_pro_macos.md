# FFCL against the reference libraries on Apple M3 Pro (macOS arm64)

FFCL against the reference libraries under `benchmark_references/`, at 10 000 samples, five feature counts, one and six threads. Every table is rendered from the committed snapshot [`benchmark_references/snapshots/apple-m3-pro-macos-arm64.json`](snapshots/apple-m3-pro-macos-arm64.json) by `benchmark_references/scripts/make_tables.py`. The Linux `x86_64` comparison lives in [`benchmark_references/README.md`](README.md), and the matching standalone FFCL table lives in [`benchmark/apple_m3_pro_macos.md`](../benchmark/apple_m3_pro_macos.md).

## How to read this

* **CPU**: Apple M3 Pro, 11 physical cores (5P + 6E), 11 hardware threads (no SMT).
* **Environment**: macOS 26.6.2 (Darwin 25.6.0, arm64, AC power).
* **Compiler and flags**: Apple clang version 21.0.0 (`clang-2100.4.1.1`) + Homebrew libomp 23.1.6; FFCL builds with `-O3` (default Release, IEEE safe, no `-mcpu=native`), OpenMP (`-Xclang -fopenmp`), `KMP_BLOCKTIME=200`, and the reference adapters build with `-O3 -DNDEBUG -mcpu=native`.
* **Ratio convention**: every library cell is **library time ÷ FFCL time**. `< 1` means the library is faster, `> 1` means slower, and the FFCL column is `1.00`. The winner is the smallest ratio in the row, so `winner_ms = winner_ratio × ffcl_ms` recovers the winner's absolute time from the two cells shown.
* **Timing**: 3 tries per dataset; a cell is the geometric mean over the 7 datasets of the per dataset mean, in ms. A multi thread cell is the best of 3 whole runs, ranked by median.
* **Datasets and conventions**: same 7 generated datasets (10 000 samples at 1, 2, 3, 4, and 10 features; 5 000 samples for `kmedoids` and `mst_single`), same leaf sizes, same markers († partial row excluded from winner, ‡ no complete reference), and same intentional empty cells as documented in [`benchmark_references/README.md`](README.md#cells-that-are-empty-on-purpose).

## Tables

## 1D

### 10000 samples, 1 thread

| workload | ffcl | pico | arborx | pdbscan | wangyiqiu | mlpack | sklearn | clustering | eleobert | winner |
|---|---|---|---|---|---|---|---|---|---|---|
| build | 1.00 (0.562177 ms) | 0.76 | 0.45 | — | — | — | — | — | — | **arborx** (0.45×, 0.250479 ms) |
| knn | 1.00 (0.189930 ms) | 1.14 | 1.59 | — | — | — | — | — | — | **ffcl** (1.00×, 0.189930 ms) |
| radius | 1.00 (3.14 ms) | 0.46 | 1.72 | — | — | — | — | — | — | **pico** (0.46×, 1.45 ms) |
| dbscan | 1.00 (0.161772 ms) | — | 5.57 | — | — | — | — | 38.91 | — | **ffcl** (1.00×, 0.161772 ms) |
| mst k=2 | 1.00 (6.64 ms) | — | 2.16 | — | — | — | — | 2.13 | — | **ffcl** (1.00×, 6.64 ms) |
| mst k=5 | 1.00 (7.73 ms) | — | 1.84 | — | — | — | — | 1.65 | — | **ffcl** (1.00×, 7.73 ms) |
| mst k=10 | 1.00 (7.56 ms) | — | 2.04 | — | — | — | — | 1.60 | — | **ffcl** (1.00×, 7.56 ms) |
| dendrogram k=2 | 1.00 (7.07 ms) | — | 2.13 | — | — | — | — | 1.83 | — | **ffcl** (1.00×, 7.07 ms) |
| dendrogram k=5 | 1.00 (8.37 ms) | — | 1.84 | — | — | — | — | 1.43 | — | **ffcl** (1.00×, 8.37 ms) |
| dendrogram k=10 | 1.00 (8.14 ms) | — | 1.98 | — | — | — | — | 1.56 | — | **ffcl** (1.00×, 8.14 ms) |
| condensed k=2 | 1.00 (7.42 ms) | — | — | — | — | — | — | 1.72 | — | **ffcl** (1.00×, 7.42 ms) |
| condensed k=5 | 1.00 (8.33 ms) | — | — | — | — | — | — | 1.49 | — | **ffcl** (1.00×, 8.33 ms) |
| condensed k=10 | 1.00 (8.18 ms) | — | — | — | — | — | — | 1.52 | — | **ffcl** (1.00×, 8.18 ms) |
| hdbscan k=2 ‡ | 1.00 (7.31 ms) | — | — | — | — | — | — | 1.79 † | — | — |
| hdbscan k=5 ‡ | 1.00 (8.57 ms) | — | — | — | — | — | — | 1.45 † | — | — |
| hdbscan k=10 ‡ | 1.00 (8.37 ms) | — | — | — | — | — | — | 1.51 † | — | — |
| kmeans | 1.00 (1.44 ms) | — | — | — | — | 5.05 | 1.64 | 7.86 | — | **ffcl** (1.00×, 1.44 ms) |

### 10000 samples, 6 threads

| workload | ffcl | pico | arborx | pdbscan | wangyiqiu | mlpack | sklearn | clustering | eleobert | winner |
|---|---|---|---|---|---|---|---|---|---|---|
| build | 1.00 (0.585794 ms) | — | 0.49 | — | — | — | — | — | — | **arborx** (0.49×, 0.284215 ms) |
| knn | 1.00 (0.043957 ms) | — | 3.39 | — | — | — | — | — | — | **ffcl** (1.00×, 0.043957 ms) |
| radius | 1.00 (0.820607 ms) | — | 3.07 | — | — | — | — | — | — | **ffcl** (1.00×, 0.820607 ms) |
| dbscan | 1.00 (0.179802 ms) | — | 7.86 | — | — | — | — | 11.89 | — | **ffcl** (1.00×, 0.179802 ms) |
| mst k=2 | 1.00 (3.20 ms) | — | 1.53 | — | — | — | — | 1.78 | — | **ffcl** (1.00×, 3.20 ms) |
| mst k=5 | 1.00 (3.13 ms) | — | 1.47 | — | — | — | — | 1.83 | — | **ffcl** (1.00×, 3.13 ms) |
| mst k=10 | 1.00 (2.93 ms) | — | 1.67 | — | — | — | — | 2.02 | — | **ffcl** (1.00×, 2.93 ms) |
| dendrogram k=2 | 1.00 (3.52 ms) | — | 1.63 | — | — | — | — | 1.67 | — | **ffcl** (1.00×, 3.52 ms) |
| dendrogram k=5 | 1.00 (4.38 ms) | — | 1.24 | — | — | — | — | 1.35 | — | **ffcl** (1.00×, 4.38 ms) |
| dendrogram k=10 | 1.00 (3.59 ms) | — | 1.60 | — | — | — | — | 1.64 | — | **ffcl** (1.00×, 3.59 ms) |
| condensed k=2 | 1.00 (3.58 ms) | — | — | — | — | — | — | 1.71 | — | **ffcl** (1.00×, 3.58 ms) |
| condensed k=5 | 1.00 (3.87 ms) | — | — | — | — | — | — | 1.47 | — | **ffcl** (1.00×, 3.87 ms) |
| condensed k=10 | 1.00 (3.72 ms) | — | — | — | — | — | — | 1.65 | — | **ffcl** (1.00×, 3.72 ms) |
| hdbscan k=2 ‡ | 1.00 (3.70 ms) | — | — | — | — | — | — | 1.66 † | — | — |
| hdbscan k=5 ‡ | 1.00 (4.41 ms) | — | — | — | — | — | — | 1.34 † | — | — |
| hdbscan k=10 ‡ | 1.00 (3.64 ms) | — | — | — | — | — | — | 1.74 † | — | — |
| kmeans | 1.00 (0.752928 ms) | — | — | — | — | — | — | 2.12 | — | **ffcl** (1.00×, 0.752928 ms) |

## 2D

### 10000 samples, 1 thread

| workload | ffcl | pico | arborx | pdbscan | wangyiqiu | mlpack | sklearn | clustering | eleobert | winner |
|---|---|---|---|---|---|---|---|---|---|---|
| build | 1.00 (0.642111 ms) | 0.70 | 0.60 | — | — | — | — | — | — | **arborx** (0.60×, 0.382575 ms) |
| knn | 1.00 (0.259596 ms) | 1.06 | 1.66 | — | — | — | — | — | — | **ffcl** (1.00×, 0.259596 ms) |
| radius | 1.00 (0.652884 ms) | 1.04 | 2.50 | — | — | — | — | — | — | **ffcl** (1.00×, 0.652884 ms) |
| dbscan | 1.00 (0.985380 ms) | — | 7.73 | 5.88 | — | — | — | 7.51 | 6.85 | **ffcl** (1.00×, 0.985380 ms) |
| mst k=2 | 1.00 (11.5 ms) | — | 2.35 | — | 1.23 | — | — | 1.94 | — | **ffcl** (1.00×, 11.5 ms) |
| mst k=5 | 1.00 (13.1 ms) | — | 2.09 | — | 1.48 | — | — | 1.30 | — | **ffcl** (1.00×, 13.1 ms) |
| mst k=10 | 1.00 (11.6 ms) | — | 2.76 | — | 2.29 | — | — | 1.60 | — | **ffcl** (1.00×, 11.6 ms) |
| dendrogram k=2 | 1.00 (11.6 ms) | — | 2.35 | — | 1.27 | — | — | 1.94 | — | **ffcl** (1.00×, 11.6 ms) |
| dendrogram k=5 | 1.00 (12.8 ms) | — | 2.19 | — | 1.57 | — | — | 1.35 | — | **ffcl** (1.00×, 12.8 ms) |
| dendrogram k=10 | 1.00 (12.2 ms) | — | 2.65 | — | 2.25 | — | — | 1.53 | — | **ffcl** (1.00×, 12.2 ms) |
| condensed k=2 | 1.00 (13.1 ms) | — | — | — | — | — | — | 1.80 | — | **ffcl** (1.00×, 13.1 ms) |
| condensed k=5 | 1.00 (13.8 ms) | — | — | — | — | — | — | 1.27 | — | **ffcl** (1.00×, 13.8 ms) |
| condensed k=10 | 1.00 (12.3 ms) | — | — | — | — | — | — | 1.55 | — | **ffcl** (1.00×, 12.3 ms) |
| hdbscan k=2 ‡ | 1.00 (11.6 ms) | — | — | — | — | — | — | 1.98 † | — | — |
| hdbscan k=5 ‡ | 1.00 (14.2 ms) | — | — | — | — | — | — | 1.24 † | — | — |
| hdbscan k=10 ‡ | 1.00 (13.2 ms) | — | — | — | — | — | — | 1.54 † | — | — |
| kmeans | 1.00 (2.27 ms) | — | — | — | — | 3.81 | 1.52 | 2.50 | — | **ffcl** (1.00×, 2.27 ms) |

### 10000 samples, 6 threads

| workload | ffcl | pico | arborx | pdbscan | wangyiqiu | mlpack | sklearn | clustering | eleobert | winner |
|---|---|---|---|---|---|---|---|---|---|---|
| build | 1.00 (0.611627 ms) | — | 0.56 | — | — | — | — | — | — | **arborx** (0.56×, 0.344047 ms) |
| knn | 1.00 (0.055277 ms) | — | 3.59 | — | — | — | — | — | — | **ffcl** (1.00×, 0.055277 ms) |
| radius | 1.00 (0.163475 ms) | — | 3.12 | — | — | — | — | — | — | **ffcl** (1.00×, 0.163475 ms) |
| dbscan | 1.00 (0.432884 ms) | — | 7.03 | 4.27 | — | — | — | 5.28 | — | **ffcl** (1.00×, 0.432884 ms) |
| mst k=2 | 1.00 (3.94 ms) | — | 1.94 | — | 1.36 | — | — | 2.24 | — | **ffcl** (1.00×, 3.94 ms) |
| mst k=5 | 1.00 (4.15 ms) | — | 1.84 | — | 1.71 | — | — | 1.87 | — | **ffcl** (1.00×, 4.15 ms) |
| mst k=10 | 1.00 (3.85 ms) | — | 2.21 | — | 2.40 | — | — | 2.04 | — | **ffcl** (1.00×, 3.85 ms) |
| dendrogram k=2 | 1.00 (4.55 ms) | — | 1.80 | — | 1.37 | — | — | 1.96 | — | **ffcl** (1.00×, 4.55 ms) |
| dendrogram k=5 | 1.00 (4.96 ms) | — | 1.66 | — | 1.64 | — | — | 1.56 | — | **ffcl** (1.00×, 4.96 ms) |
| dendrogram k=10 | 1.00 (4.41 ms) | — | 2.07 | — | 2.20 | — | — | 1.80 | — | **ffcl** (1.00×, 4.41 ms) |
| condensed k=2 | 1.00 (4.62 ms) | — | — | — | — | — | — | 1.99 | — | **ffcl** (1.00×, 4.62 ms) |
| condensed k=5 | 1.00 (4.81 ms) | — | — | — | — | — | — | 1.68 | — | **ffcl** (1.00×, 4.81 ms) |
| condensed k=10 | 1.00 (4.48 ms) | — | — | — | — | — | — | 1.90 | — | **ffcl** (1.00×, 4.48 ms) |
| hdbscan k=2 ‡ | 1.00 (4.66 ms) | — | — | — | — | — | — | 2.06 † | — | — |
| hdbscan k=5 ‡ | 1.00 (4.86 ms) | — | — | — | — | — | — | 1.66 † | — | — |
| hdbscan k=10 ‡ | 1.00 (4.65 ms) | — | — | — | — | — | — | 1.76 † | — | — |
| kmeans | 1.00 (0.879447 ms) | — | — | — | — | — | — | 2.87 | — | **ffcl** (1.00×, 0.879447 ms) |

## 3D

### 10000 samples, 1 thread

| workload | ffcl | pico | arborx | pdbscan | wangyiqiu | mlpack | sklearn | clustering | eleobert | winner |
|---|---|---|---|---|---|---|---|---|---|---|
| build | 1.00 (0.660008 ms) | 0.80 | 0.72 | — | — | — | — | — | — | **arborx** (0.72×, 0.472886 ms) |
| knn | 1.00 (0.363389 ms) | 1.07 | 1.93 | — | — | — | — | — | — | **ffcl** (1.00×, 0.363389 ms) |
| radius | 1.00 (0.394550 ms) | 1.11 | 3.12 | — | — | — | — | — | — | **ffcl** (1.00×, 0.394550 ms) |
| dbscan | 1.00 (3.23 ms) | — | 2.97 | 2.84 | — | — | — | 1.86 | 1.60 | **ffcl** (1.00×, 3.23 ms) |
| mst k=2 | 1.00 (20.3 ms) | — | 2.23 | — | 1.29 | — | — | 1.72 | — | **ffcl** (1.00×, 20.3 ms) |
| mst k=5 | 1.00 (19.9 ms) | — | 2.35 | — | 1.98 | — | — | 1.20 | — | **ffcl** (1.00×, 19.9 ms) |
| mst k=10 | 1.00 (17.9 ms) | — | 3.35 | — | 3.14 | — | — | 1.51 | — | **ffcl** (1.00×, 17.9 ms) |
| dendrogram k=2 | 1.00 (19.5 ms) | — | 2.45 | — | 1.44 | — | — | 1.84 | — | **ffcl** (1.00×, 19.5 ms) |
| dendrogram k=5 | 1.00 (20.3 ms) | — | 2.45 | — | 2.03 | — | — | 1.17 | — | **ffcl** (1.00×, 20.3 ms) |
| dendrogram k=10 | 1.00 (19.2 ms) | — | 3.12 | — | 3.14 | — | — | 1.42 | — | **ffcl** (1.00×, 19.2 ms) |
| condensed k=2 | 1.00 (21.6 ms) | — | — | — | — | — | — | 1.60 | — | **ffcl** (1.00×, 21.6 ms) |
| condensed k=5 | 1.00 (20.3 ms) | — | — | — | — | — | — | 1.16 | — | **ffcl** (1.00×, 20.3 ms) |
| condensed k=10 | 1.00 (18.8 ms) | — | — | — | — | — | — | 1.48 | — | **ffcl** (1.00×, 18.8 ms) |
| hdbscan k=2 ‡ | 1.00 (19.8 ms) | — | — | — | — | — | — | 1.78 † | — | — |
| hdbscan k=5 ‡ | 1.00 (20.2 ms) | — | — | — | — | — | — | 1.21 † | — | — |
| hdbscan k=10 ‡ | 1.00 (18.8 ms) | — | — | — | — | — | — | 1.44 † | — | — |
| kmeans | 1.00 (3.76 ms) | — | — | — | — | 3.70 | 1.38 | 1.53 | — | **ffcl** (1.00×, 3.76 ms) |

### 10000 samples, 6 threads

| workload | ffcl | pico | arborx | pdbscan | wangyiqiu | mlpack | sklearn | clustering | eleobert | winner |
|---|---|---|---|---|---|---|---|---|---|---|
| build | 1.00 (0.648397 ms) | — | 0.70 | — | — | — | — | — | — | **arborx** (0.70×, 0.454366 ms) |
| knn | 1.00 (0.076155 ms) | — | 3.62 | — | — | — | — | — | — | **ffcl** (1.00×, 0.076155 ms) |
| radius | 1.00 (0.082515 ms) | — | 5.19 | — | — | — | — | — | — | **ffcl** (1.00×, 0.082515 ms) |
| dbscan | 1.00 (1.19 ms) | — | 3.52 | 2.21 | — | — | — | 1.62 | — | **ffcl** (1.00×, 1.19 ms) |
| mst k=2 | 1.00 (5.75 ms) | — | 2.04 | — | 1.90 | — | — | 1.98 | — | **ffcl** (1.00×, 5.75 ms) |
| mst k=5 | 1.00 (5.77 ms) | — | 2.07 | — | 2.68 | — | — | 1.55 | — | **ffcl** (1.00×, 5.77 ms) |
| mst k=10 | 1.00 (5.34 ms) | — | 2.61 | — | 3.38 | — | — | 1.82 | — | **ffcl** (1.00×, 5.34 ms) |
| dendrogram k=2 | 1.00 (6.26 ms) | — | 1.98 | — | 1.39 | — | — | 1.80 | — | **ffcl** (1.00×, 6.26 ms) |
| dendrogram k=5 | 1.00 (6.29 ms) | — | 1.99 | — | 2.03 | — | — | 1.42 | — | **ffcl** (1.00×, 6.29 ms) |
| dendrogram k=10 | 1.00 (5.69 ms) | — | 2.49 | — | 3.13 | — | — | 1.74 | — | **ffcl** (1.00×, 5.69 ms) |
| condensed k=2 | 1.00 (6.40 ms) | — | — | — | — | — | — | 1.80 | — | **ffcl** (1.00×, 6.40 ms) |
| condensed k=5 | 1.00 (6.46 ms) | — | — | — | — | — | — | 1.39 | — | **ffcl** (1.00×, 6.46 ms) |
| condensed k=10 | 1.00 (5.75 ms) | — | — | — | — | — | — | 1.78 | — | **ffcl** (1.00×, 5.75 ms) |
| hdbscan k=2 ‡ | 1.00 (6.45 ms) | — | — | — | — | — | — | 1.81 † | — | — |
| hdbscan k=5 ‡ | 1.00 (6.54 ms) | — | — | — | — | — | — | 1.40 † | — | — |
| hdbscan k=10 ‡ | 1.00 (5.87 ms) | — | — | — | — | — | — | 1.68 † | — | — |
| kmeans | 1.00 (1.18 ms) | — | — | — | — | — | — | 2.23 | — | **ffcl** (1.00×, 1.18 ms) |

## 4D

### 10000 samples, 1 thread

| workload | ffcl | pico | arborx | pdbscan | wangyiqiu | mlpack | sklearn | clustering | eleobert | winner |
|---|---|---|---|---|---|---|---|---|---|---|
| build | 1.00 (0.675652 ms) | 0.89 | 0.56 | — | — | — | — | — | — | **arborx** (0.56×, 0.378624 ms) |
| knn | 1.00 (0.547619 ms) | 1.08 | 2.32 | — | — | — | — | — | — | **ffcl** (1.00×, 0.547619 ms) |
| radius | 1.00 (0.289512 ms) | 1.20 | 3.63 | — | — | — | — | — | — | **ffcl** (1.00×, 0.289512 ms) |
| dbscan | 1.00 (3.74 ms) | — | 2.34 | 2.75 | — | — | — | 4.28 | — | **ffcl** (1.00×, 3.74 ms) |
| mst k=2 | 1.00 (32.1 ms) | — | 2.69 | — | 1.53 | — | — | 1.21 | — | **ffcl** (1.00×, 32.1 ms) |
| mst k=5 | 1.00 (30.7 ms) | — | 3.05 | — | 2.29 | — | — | 0.85 | — | **clustering** (0.85×, 26.2 ms) |
| mst k=10 | 1.00 (28.3 ms) | — | 4.01 | — | 4.05 | — | — | 1.35 | — | **ffcl** (1.00×, 28.3 ms) |
| dendrogram k=2 | 1.00 (32.8 ms) | — | 2.94 | — | 1.53 | — | — | 1.22 | — | **ffcl** (1.00×, 32.8 ms) |
| dendrogram k=5 | 1.00 (31.3 ms) | — | 3.12 | — | 2.33 | — | — | 0.83 | — | **clustering** (0.83×, 26.1 ms) |
| dendrogram k=10 | 1.00 (28.8 ms) | — | 4.07 | — | 3.91 | — | — | 1.03 | — | **ffcl** (1.00×, 28.8 ms) |
| condensed k=2 | 1.00 (32.7 ms) | — | — | — | — | — | — | 1.20 | — | **ffcl** (1.00×, 32.7 ms) |
| condensed k=5 | 1.00 (31.4 ms) | — | — | — | — | — | — | 0.84 | — | **clustering** (0.84×, 26.3 ms) |
| condensed k=10 | 1.00 (29.4 ms) | — | — | — | — | — | — | 1.06 | — | **ffcl** (1.00×, 29.4 ms) |
| hdbscan k=2 ‡ | 1.00 (33.1 ms) | — | — | — | — | — | — | 1.21 † | — | — |
| hdbscan k=5 ‡ | 1.00 (31.3 ms) | — | — | — | — | — | — | 0.86 † | — | — |
| hdbscan k=10 ‡ | 1.00 (28.8 ms) | — | — | — | — | — | — | 1.06 † | — | — |
| kmeans | 1.00 (3.98 ms) | — | — | — | — | 3.61 | 1.37 | 2.92 | — | **ffcl** (1.00×, 3.98 ms) |

### 10000 samples, 6 threads

| workload | ffcl | pico | arborx | pdbscan | wangyiqiu | mlpack | sklearn | clustering | eleobert | winner |
|---|---|---|---|---|---|---|---|---|---|---|
| build | 1.00 (0.670531 ms) | — | 0.60 | — | — | — | — | — | — | **arborx** (0.60×, 0.404097 ms) |
| knn | 1.00 (0.121873 ms) | — | 2.91 | — | — | — | — | — | — | **ffcl** (1.00×, 0.121873 ms) |
| radius | 1.00 (0.060758 ms) | — | 5.38 | — | — | — | — | — | — | **ffcl** (1.00×, 0.060758 ms) |
| dbscan | 1.00 (2.24 ms) | — | 1.69 | 0.94 | — | — | — | 1.70 | — | **pdbscan** (0.94×, 2.11 ms) |
| mst k=2 | 1.00 (8.80 ms) | — | 2.31 | — | 1.70 | — | — | 1.49 | — | **ffcl** (1.00×, 8.80 ms) |
| mst k=5 | 1.00 (8.64 ms) | — | 2.44 | — | 2.43 | — | — | 1.16 | — | **ffcl** (1.00×, 8.64 ms) |
| mst k=10 | 1.00 (7.84 ms) | — | 3.17 | — | 4.07 | — | — | 1.31 | — | **ffcl** (1.00×, 7.84 ms) |
| dendrogram k=2 | 1.00 (12.1 ms) | — | 1.76 | — | 1.26 | — | — | 1.09 | — | **ffcl** (1.00×, 12.1 ms) |
| dendrogram k=5 | 1.00 (10.6 ms) | — | 2.04 | — | 1.88 | — | — | 0.97 | — | **clustering** (0.97×, 10.3 ms) |
| dendrogram k=10 | 1.00 (8.78 ms) | — | 2.86 | — | 3.40 | — | — | 1.23 | — | **ffcl** (1.00×, 8.78 ms) |
| condensed k=2 | 1.00 (10.3 ms) | — | — | — | — | — | — | 1.21 | — | **ffcl** (1.00×, 10.3 ms) |
| condensed k=5 | 1.00 (9.38 ms) | — | — | — | — | — | — | 1.07 | — | **ffcl** (1.00×, 9.38 ms) |
| condensed k=10 | 1.00 (8.47 ms) | — | — | — | — | — | — | 1.27 | — | **ffcl** (1.00×, 8.47 ms) |
| hdbscan k=2 ‡ | 1.00 (10.6 ms) | — | — | — | — | — | — | 1.29 † | — | — |
| hdbscan k=5 ‡ | 1.00 (9.39 ms) | — | — | — | — | — | — | 1.06 † | — | — |
| hdbscan k=10 ‡ | 1.00 (8.64 ms) | — | — | — | — | — | — | 1.22 † | — | — |
| kmeans | 1.00 (1.71 ms) | — | — | — | — | — | — | 2.57 | — | **ffcl** (1.00×, 1.71 ms) |

## 10D

### 10000 samples, 1 thread

| workload | ffcl | pico | arborx | pdbscan | wangyiqiu | mlpack | sklearn | clustering | eleobert | winner |
|---|---|---|---|---|---|---|---|---|---|---|
| build | 1.00 (0.802311 ms) | 1.24 | 0.86 | — | — | — | — | — | — | **arborx** (0.86×, 0.688499 ms) |
| knn | 1.00 (6.26 ms) | 1.06 | 3.18 | — | — | — | — | — | — | **ffcl** (1.00×, 6.26 ms) |
| radius | 1.00 (0.414340 ms) | 0.99 | 3.46 | — | — | — | — | — | — | **pico** (0.99×, 0.409582 ms) |
| dbscan | 1.00 (5.02 ms) | — | — | 2.66 | — | — | — | 8.20 | — | **ffcl** (1.00×, 5.02 ms) |
| mst k=2 | 1.00 (283 ms) | — | 3.92 | — | 6.63 | — | — | 0.78 | — | **clustering** (0.78×, 222 ms) |
| mst k=5 | 1.00 (232 ms) | — | 5.05 | — | — | — | — | 0.63 | — | **clustering** (0.63×, 146 ms) |
| mst k=10 | 1.00 (199 ms) | — | 6.00 | — | — | — | — | 0.84 | — | **clustering** (0.84×, 167 ms) |
| dendrogram k=2 | 1.00 (283 ms) | — | 3.88 | — | 6.66 | — | — | 0.80 | — | **clustering** (0.80×, 226 ms) |
| dendrogram k=5 | 1.00 (232 ms) | — | 5.02 | — | — | — | — | 0.62 | — | **clustering** (0.62×, 145 ms) |
| dendrogram k=10 | 1.00 (207 ms) | — | 6.08 | — | — | — | — | 0.77 | — | **clustering** (0.77×, 159 ms) |
| condensed k=2 | 1.00 (299 ms) | — | — | — | — | — | — | 0.75 | — | **clustering** (0.75×, 223 ms) |
| condensed k=5 | 1.00 (235 ms) | — | — | — | — | — | — | 0.62 | — | **clustering** (0.62×, 145 ms) |
| condensed k=10 | 1.00 (203 ms) | — | — | — | — | — | — | 0.78 | — | **clustering** (0.78×, 159 ms) |
| hdbscan k=2 ‡ | 1.00 (284 ms) | — | — | — | — | — | — | 0.78 † | — | — |
| hdbscan k=5 ‡ | 1.00 (237 ms) | — | — | — | — | — | — | 0.60 † | — | — |
| hdbscan k=10 ‡ | 1.00 (202 ms) | — | — | — | — | — | — | 0.79 † | — | — |
| kmeans | 1.00 (10.3 ms) | — | — | — | — | 2.33 | 0.82 | 0.65 | — | **clustering** (0.65×, 6.67 ms) |

### 10000 samples, 6 threads

| workload | ffcl | pico | arborx | pdbscan | wangyiqiu | mlpack | sklearn | clustering | eleobert | winner |
|---|---|---|---|---|---|---|---|---|---|---|
| build | 1.00 (0.810928 ms) | — | 0.76 | — | — | — | — | — | — | **arborx** (0.76×, 0.614652 ms) |
| knn | 1.00 (1.30 ms) | — | 3.39 | — | — | — | — | — | — | **ffcl** (1.00×, 1.30 ms) |
| radius | 1.00 (0.091838 ms) | — | 6.40 | — | — | — | — | — | — | **ffcl** (1.00×, 0.091838 ms) |
| dbscan | 1.00 (3.17 ms) | — | — | 1.08 | — | — | — | 3.21 | — | **ffcl** (1.00×, 3.17 ms) |
| mst k=2 | 1.00 (77.9 ms) | — | 2.86 | — | 5.61 | — | — | 0.77 | — | **clustering** (0.77×, 59.8 ms) |
| mst k=5 | 1.00 (59.3 ms) | — | 4.02 | — | — | — | — | 0.60 | — | **clustering** (0.60×, 35.5 ms) |
| mst k=10 | 1.00 (48.6 ms) | — | 5.00 | — | — | — | — | 0.79 | — | **clustering** (0.79×, 38.3 ms) |
| dendrogram k=2 | 1.00 (72.2 ms) | — | 3.02 | — | 6.17 | — | — | 0.85 | — | **clustering** (0.85×, 61.3 ms) |
| dendrogram k=5 | 1.00 (58.0 ms) | — | 4.04 | — | — | — | — | 0.61 | — | **clustering** (0.61×, 35.6 ms) |
| dendrogram k=10 | 1.00 (49.6 ms) | — | 4.90 | — | — | — | — | 0.79 | — | **clustering** (0.79×, 39.1 ms) |
| condensed k=2 | 1.00 (72.1 ms) | — | — | — | — | — | — | 0.86 | — | **clustering** (0.86×, 61.8 ms) |
| condensed k=5 | 1.00 (57.9 ms) | — | — | — | — | — | — | 0.62 | — | **clustering** (0.62×, 35.9 ms) |
| condensed k=10 | 1.00 (49.0 ms) | — | — | — | — | — | — | 0.79 | — | **clustering** (0.79×, 38.5 ms) |
| hdbscan k=2 ‡ | 1.00 (71.4 ms) | — | — | — | — | — | — | 0.87 † | — | — |
| hdbscan k=5 ‡ | 1.00 (59.5 ms) | — | — | — | — | — | — | 0.60 † | — | — |
| hdbscan k=10 ‡ | 1.00 (49.4 ms) | — | — | — | — | — | — | 0.78 † | — | — |
| kmeans | 1.00 (3.28 ms) | — | — | — | — | — | — | 0.97 | — | **clustering** (0.97×, 3.19 ms) |

## Capped rows, 5 000 samples

The single tree MST is quadratic in the sample count and KMedoids builds a full distance matrix, so both are measured at 5 000 samples only. The single tree MST is at k = 2. Neither has a reference in this pass, so both rows have no complete reference (‡).

### 1 thread

| dim | workload | ffcl | pico | arborx | pdbscan | wangyiqiu | mlpack | sklearn | clustering | eleobert | winner |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | mst_single k=2 ‡ | 1.00 (26.2 ms) | — | — | — | — | — | — | — | — | — |
| 1 | kmedoids ‡ | 1.00 (93.8 ms) | — | — | — | — | — | — | — | — | — |
| 2 | mst_single k=2 ‡ | 1.00 (17.0 ms) | — | — | — | — | — | — | — | — | — |
| 2 | kmedoids ‡ | 1.00 (122 ms) | — | — | — | — | — | — | — | — | — |
| 3 | mst_single k=2 ‡ | 1.00 (27.3 ms) | — | — | — | — | — | — | — | — | — |
| 3 | kmedoids ‡ | 1.00 (132 ms) | — | — | — | — | — | — | — | — | — |
| 4 | mst_single k=2 ‡ | 1.00 (46.4 ms) | — | — | — | — | — | — | — | — | — |
| 4 | kmedoids ‡ | 1.00 (122 ms) | — | — | — | — | — | — | — | — | — |
| 10 | mst_single k=2 ‡ | 1.00 (154 ms) | — | — | — | — | — | — | — | — | — |
| 10 | kmedoids ‡ | 1.00 (114 ms) | — | — | — | — | — | — | — | — | — |

### 6 threads

| dim | workload | ffcl | pico | arborx | pdbscan | wangyiqiu | mlpack | sklearn | clustering | eleobert | winner |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | mst_single k=2 ‡ | 1.00 (29.4 ms) | — | — | — | — | — | — | — | — | — |
| 1 | kmedoids ‡ | 1.00 (42.0 ms) | — | — | — | — | — | — | — | — | — |
| 2 | mst_single k=2 ‡ | 1.00 (17.2 ms) | — | — | — | — | — | — | — | — | — |
| 2 | kmedoids ‡ | 1.00 (35.8 ms) | — | — | — | — | — | — | — | — | — |
| 3 | mst_single k=2 ‡ | 1.00 (28.2 ms) | — | — | — | — | — | — | — | — | — |
| 3 | kmedoids ‡ | 1.00 (36.9 ms) | — | — | — | — | — | — | — | — | — |
| 4 | mst_single k=2 ‡ | 1.00 (45.8 ms) | — | — | — | — | — | — | — | — | — |
| 4 | kmedoids ‡ | 1.00 (34.4 ms) | — | — | — | — | — | — | — | — | — |
| 10 | mst_single k=2 ‡ | 1.00 (156 ms) | — | — | — | — | — | — | — | — | — |
| 10 | kmedoids ‡ | 1.00 (31.7 ms) | — | — | — | — | — | — | — | — | — |

## Findings

FFCL is fastest in **103 of 140** comparable cells, median rank **1**, geometric mean **1.09×** off the best measured library.

The other **50** rows (‡) have no complete reference cell, so FFCL is the only entrant and the winner column is a dash rather than `ffcl`. They are excluded from the ranks below, which compare measured libraries only.

| workload | FFCL median rank | fastest measured reference |
|---|---|---|
| build | 2 | arborx (10/10) |
| knn | 1 | pico (5/10) |
| radius | 1 | pico (5/10) |
| dbscan | 1 | pdbscan (5/10) |
| mst | 1 | clustering (22/30) |
| dendrogram | 1 | clustering (23/30) |
| condensed | 1 | clustering (30/30) |
| kmeans | 1 | clustering (6/10) |

### By workload

| workload | against | mean ratio (library ÷ FFCL) | cells |
|---|---|---|---|
| build | pico | 0.86× | 5 |
| build | arborx | 0.62× | 10 |
| knn | pico | 1.08× | 5 |
| knn | arborx | 2.64× | 10 |
| radius | pico | 0.91× | 5 |
| radius | arborx | 3.52× | 10 |
| dbscan | arborx | 4.21× | 8 |
| dbscan | pdbscan | 2.42× | 8 |
| dbscan | eleobert | 3.31× | 2 |
| dbscan | clustering | 5.04× | 10 |
| mst | arborx | 2.59× | 30 |
| mst | wangyiqiu | 2.36× | 20 |
| mst | clustering | 1.36× | 30 |
| dendrogram | arborx | 2.52× | 30 |
| dendrogram | wangyiqiu | 2.22× | 20 |
| dendrogram | clustering | 1.26× | 30 |
| condensed | clustering | 1.27× | 30 |
| kmeans | mlpack | 3.59× | 5 |
| kmeans | sklearn | 1.31× | 5 |
| kmeans | clustering | 2.13× | 10 |

A ratio above 1 means FFCL is faster than that library on those rows, and below 1 means the reference library is faster, matching the tables above.

Cells where a measured reference is more than 1.5× faster than FFCL (ratio < 0.67):

| library | row | samples | features | threads | ratio |
|---|---|---|---|---|---|
| arborx | build | 10000 | 1 | 1 | 0.45 |
| pico | radius | 10000 | 1 | 1 | 0.46 |
| arborx | build | 10000 | 1 | 6 | 0.49 |
| arborx | build | 10000 | 4 | 1 | 0.56 |
| arborx | build | 10000 | 2 | 6 | 0.56 |
| arborx | build | 10000 | 2 | 1 | 0.60 |
| clustering | mst k=5 | 10000 | 10 | 6 | 0.60 |
| arborx | build | 10000 | 4 | 6 | 0.60 |
| clustering | dendrogram k=5 | 10000 | 10 | 6 | 0.61 |
| clustering | condensed k=5 | 10000 | 10 | 1 | 0.62 |
| clustering | condensed k=5 | 10000 | 10 | 6 | 0.62 |
| clustering | dendrogram k=5 | 10000 | 10 | 1 | 0.62 |
| clustering | mst k=5 | 10000 | 10 | 1 | 0.63 |
| clustering | kmeans | 10000 | 10 | 1 | 0.65 |

## Platform caveats

* macOS lacks userland hard CPU pinning (`taskset`), so 6 thread rows span 5 Performance cores and 1 Efficiency core. `bench_env.sh` sets `KMP_BLOCKTIME=200` on Darwin so Homebrew `libomp` matches Linux OpenMP active wait behavior.
* Two reference libraries and one dependency needed minimal local portability fixes with no algorithmic changes to build or run cleanly on macOS arm64: `Lallapallooza/clustering@6a7ca58` (guard `minDistBatchedAvx2F32` and `packedBScratchSizeFloats*` outside `CLUSTERING_USE_AVX2`, and size chunk scratch when AVX2 is disabled), its thread pool dependency `Lallapallooza/citor` (keep `FutexFallbackState` alive across static teardown on macOS `libc++`), and `wangyiqiu/hdbscan@e120dcf` (include `<cstdint>` and use `uint64_t` for `parlay::hash64` on arm64).

## Reproducing

```sh
python3 benchmark_references/scripts/make_tables.py --from-snapshot benchmark_references/snapshots/apple-m3-pro-macos-arm64.json --output benchmark_references/apple_m3_pro_macos.md
```

