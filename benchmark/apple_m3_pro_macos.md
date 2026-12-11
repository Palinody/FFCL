# FFCL benchmark on Apple M3 Pro (macOS arm64)

FFCL alone, in milliseconds. Every number in this report is rendered from the committed snapshot [`benchmark/snapshots/apple-m3-pro-macos-arm64.json`](snapshots/apple-m3-pro-macos-arm64.json) by `benchmark/scripts/make_tables.py`. The Linux `x86_64` baseline lives in [`benchmark/README.md`](README.md), and the matching reference comparison lives in [`benchmark_references/apple_m3_pro_macos.md`](../benchmark_references/apple_m3_pro_macos.md).

## How to read this

* **Machine**: Apple M3 Pro, 11 physical cores (5P + 6E), 11 hardware threads (no SMT), 18 GB unified memory, AC power.
* **OS**: macOS 26.6.2 (Darwin 25.6.0, arm64).
* **Compiler**: Apple clang version 21.0.0 (`clang-2100.4.1.1`) + Homebrew libomp 23.1.6.
* **Flags**: `-O3` (default Release, IEEE safe, no `-mcpu=native`), OpenMP (`-Xclang -fopenmp`), `KMP_BLOCKTIME=200` (Darwin parity with Linux active wait; no `taskset` on macOS).
* **Snapshot**: base commit `e7fd8bc`, 11 December 2026.
* **Timing**: each workload runs 3 times per dataset; a table cell is the geometric mean over the 7 datasets of the per dataset mean, in **ms**. Only the mean is shown. A multi thread cell is the best of 3 whole runs, ranked by median.
* **Datasets**: the 7 generated sets of `MakeClusteringDatasets.py`, 10 000 samples each, at 1, 2, 3, 4, and 10 features. `kmedoids` and the single tree MST are capped at 5 000 samples.
* **Leaf size**: `max(16, sqrt(n)/3)`, equal to 33 at 10 000 samples and 23 at the 5 000 sample cap.

## Notes

* At 1 thread, FFCL on Apple M3 Pro is faster than the Intel Core i5 9600KF Linux baseline in every cell (95 of 95), spanning 1.11× to 1.49× on 1D, 2D, and 3D tree and HDBSCAN rows (excluding radius), 1.57× to 2.01× on DBSCAN, and 2.20× to 2.50× on 10D MST and HDBSCAN.
* At 6 threads, FFCL on Apple M3 Pro is faster in 91 of 95 cells, peaking at 2.48× on 3D DBSCAN (1.19 ms vs 2.94 ms) and 2.33× on 2D DBSCAN (0.43 ms vs 1.01 ms). The 4 slower cells are 2D, 3D, 4D, and 10D `kmeans` (0.73× to 0.96×), where the Linux baseline ran `-Ofast -march=native` (+34% to 53% on KMeans) and the asymmetric 5P + 6E core layout places the 6th OpenMP worker on an Efficiency core at Hamerly per iteration barriers.
* Homebrew `libomp` defaults to `KMP_BLOCKTIME=0ms` on macOS, putting worker threads to sleep after every parallel region and slowing 2D KMeans at 6 threads by 2.64× (2.32 ms vs 0.88 ms). `bench_env.sh` sets `KMP_BLOCKTIME=200` on Darwin to match Linux OpenMP active wait behavior.

## 1D

### 1 thread

| workload | n = 10000 |
|---|---|
| build | 0.562177 |
| knn | 0.189930 |
| radius | 3.14 |
| dbscan | 0.161772 |
| mst k=2 | 6.64 |
| mst k=5 | 7.73 |
| mst k=10 | 7.56 |
| dendrogram k=2 | 7.07 |
| dendrogram k=5 | 8.37 |
| dendrogram k=10 | 8.14 |
| condensed k=2 | 7.42 |
| condensed k=5 | 8.33 |
| condensed k=10 | 8.18 |
| hdbscan k=2 | 7.31 |
| hdbscan k=5 | 8.57 |
| hdbscan k=10 | 8.37 |
| kmeans | 1.44 |

### 6 threads

| workload | n = 10000 |
|---|---|
| build | 0.585794 |
| knn | 0.043957 |
| radius | 0.820607 |
| dbscan | 0.179802 |
| mst k=2 | 3.20 |
| mst k=5 | 3.13 |
| mst k=10 | 2.93 |
| dendrogram k=2 | 3.52 |
| dendrogram k=5 | 4.38 |
| dendrogram k=10 | 3.59 |
| condensed k=2 | 3.58 |
| condensed k=5 | 3.87 |
| condensed k=10 | 3.72 |
| hdbscan k=2 | 3.70 |
| hdbscan k=5 | 4.41 |
| hdbscan k=10 | 3.64 |
| kmeans | 0.752928 |

## 2D

### 1 thread

| workload | n = 10000 |
|---|---|
| build | 0.642111 |
| knn | 0.259596 |
| radius | 0.652884 |
| dbscan | 0.985380 |
| mst k=2 | 11.5 |
| mst k=5 | 13.1 |
| mst k=10 | 11.6 |
| dendrogram k=2 | 11.6 |
| dendrogram k=5 | 12.8 |
| dendrogram k=10 | 12.2 |
| condensed k=2 | 13.1 |
| condensed k=5 | 13.8 |
| condensed k=10 | 12.3 |
| hdbscan k=2 | 11.6 |
| hdbscan k=5 | 14.2 |
| hdbscan k=10 | 13.2 |
| kmeans | 2.27 |

### 6 threads

| workload | n = 10000 |
|---|---|
| build | 0.611627 |
| knn | 0.055277 |
| radius | 0.163475 |
| dbscan | 0.432884 |
| mst k=2 | 3.94 |
| mst k=5 | 4.15 |
| mst k=10 | 3.85 |
| dendrogram k=2 | 4.55 |
| dendrogram k=5 | 4.96 |
| dendrogram k=10 | 4.41 |
| condensed k=2 | 4.62 |
| condensed k=5 | 4.81 |
| condensed k=10 | 4.48 |
| hdbscan k=2 | 4.66 |
| hdbscan k=5 | 4.86 |
| hdbscan k=10 | 4.65 |
| kmeans | 0.879447 |

## 3D

### 1 thread

| workload | n = 10000 |
|---|---|
| build | 0.660008 |
| knn | 0.363389 |
| radius | 0.394550 |
| dbscan | 3.23 |
| mst k=2 | 20.3 |
| mst k=5 | 19.9 |
| mst k=10 | 17.9 |
| dendrogram k=2 | 19.5 |
| dendrogram k=5 | 20.3 |
| dendrogram k=10 | 19.2 |
| condensed k=2 | 21.6 |
| condensed k=5 | 20.3 |
| condensed k=10 | 18.8 |
| hdbscan k=2 | 19.8 |
| hdbscan k=5 | 20.2 |
| hdbscan k=10 | 18.8 |
| kmeans | 3.76 |

### 6 threads

| workload | n = 10000 |
|---|---|
| build | 0.648397 |
| knn | 0.076155 |
| radius | 0.082515 |
| dbscan | 1.19 |
| mst k=2 | 5.75 |
| mst k=5 | 5.77 |
| mst k=10 | 5.34 |
| dendrogram k=2 | 6.26 |
| dendrogram k=5 | 6.29 |
| dendrogram k=10 | 5.69 |
| condensed k=2 | 6.40 |
| condensed k=5 | 6.46 |
| condensed k=10 | 5.75 |
| hdbscan k=2 | 6.45 |
| hdbscan k=5 | 6.54 |
| hdbscan k=10 | 5.87 |
| kmeans | 1.18 |

## 4D

### 1 thread

| workload | n = 10000 |
|---|---|
| build | 0.675652 |
| knn | 0.547619 |
| radius | 0.289512 |
| dbscan | 3.74 |
| mst k=2 | 32.1 |
| mst k=5 | 30.7 |
| mst k=10 | 28.3 |
| dendrogram k=2 | 32.8 |
| dendrogram k=5 | 31.3 |
| dendrogram k=10 | 28.8 |
| condensed k=2 | 32.7 |
| condensed k=5 | 31.4 |
| condensed k=10 | 29.4 |
| hdbscan k=2 | 33.1 |
| hdbscan k=5 | 31.3 |
| hdbscan k=10 | 28.8 |
| kmeans | 3.98 |

### 6 threads

| workload | n = 10000 |
|---|---|
| build | 0.670531 |
| knn | 0.121873 |
| radius | 0.060758 |
| dbscan | 2.24 |
| mst k=2 | 8.80 |
| mst k=5 | 8.64 |
| mst k=10 | 7.84 |
| dendrogram k=2 | 12.1 |
| dendrogram k=5 | 10.6 |
| dendrogram k=10 | 8.78 |
| condensed k=2 | 10.3 |
| condensed k=5 | 9.38 |
| condensed k=10 | 8.47 |
| hdbscan k=2 | 10.6 |
| hdbscan k=5 | 9.39 |
| hdbscan k=10 | 8.64 |
| kmeans | 1.71 |

## 10D

### 1 thread

| workload | n = 10000 |
|---|---|
| build | 0.802311 |
| knn | 6.26 |
| radius | 0.414340 |
| dbscan | 5.02 |
| mst k=2 | 283 |
| mst k=5 | 232 |
| mst k=10 | 199 |
| dendrogram k=2 | 283 |
| dendrogram k=5 | 232 |
| dendrogram k=10 | 207 |
| condensed k=2 | 299 |
| condensed k=5 | 235 |
| condensed k=10 | 203 |
| hdbscan k=2 | 284 |
| hdbscan k=5 | 237 |
| hdbscan k=10 | 202 |
| kmeans | 10.3 |

### 6 threads

| workload | n = 10000 |
|---|---|
| build | 0.810928 |
| knn | 1.30 |
| radius | 0.091838 |
| dbscan | 3.17 |
| mst k=2 | 77.9 |
| mst k=5 | 59.3 |
| mst k=10 | 48.6 |
| dendrogram k=2 | 72.2 |
| dendrogram k=5 | 58.0 |
| dendrogram k=10 | 49.6 |
| condensed k=2 | 72.1 |
| condensed k=5 | 57.9 |
| condensed k=10 | 49.0 |
| hdbscan k=2 | 71.4 |
| hdbscan k=5 | 59.5 |
| hdbscan k=10 | 49.4 |
| kmeans | 3.28 |

## Capped rows, 5 000 samples

The single tree MST is quadratic in the sample count and KMedoids builds a full distance matrix, so both are measured at 5 000 samples only. The single tree MST is at k = 2.

### 1 thread

| dim | mst_single k=2 | kmedoids |
|---|---|---|
| 1 | 26.2 | 93.8 |
| 2 | 17.0 | 122 |
| 3 | 27.3 | 132 |
| 4 | 46.4 | 122 |
| 10 | 154 | 114 |

### 6 threads

| dim | mst_single k=2 | kmedoids |
|---|---|---|
| 1 | 29.4 | 42.0 |
| 2 | 17.2 | 35.8 |
| 3 | 28.2 | 36.9 |
| 4 | 45.8 | 34.4 |
| 10 | 156 | 31.7 |

## Reproducing

```sh
python3 benchmark/scripts/make_tables.py --from-snapshot benchmark/snapshots/apple-m3-pro-macos-arm64.json --output benchmark/apple_m3_pro_macos.md
```
