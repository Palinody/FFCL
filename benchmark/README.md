# FFCL benchmark

FFCL alone, in milliseconds. Every number is a pure function of the cell files under `benchmark/bin/results/cells/`, one file per table cell; `benchmark/scripts/make_tables.py` renders this document from them. The cross-library comparison lives in [`benchmark_references/README.md`](../benchmark_references/README.md).

For Apple Silicon results (190 cells on Apple M3 Pro, macOS arm64), see [`benchmark/apple_m3_pro_macos.md`](apple_m3_pro_macos.md).

## How to read this

- **Machine**: Intel(R) Core(TM) i5-9600KF CPU @ 3.70GHz, 6 physical cores, 6 hardware threads (no SMT), governor `performance`.
- **Timing**: each workload runs 3 times per dataset; a table cell is the geometric mean over the 7 datasets of the per-dataset mean, in **ms**. Only the mean is shown. A multi-thread cell is the best of 3 whole runs, ranked by median.
- **Datasets**: the 7 generated sets of `MakeClusteringDatasets.py`, 10 000 samples each, at 1, 2, 3, 4 and 10 features. `kmedoids` and the single-tree MST are capped at 5 000 samples.
- **Leaf size**: `max(16, sqrt(n)/3)` — 33 at 10 000 samples and 23 at the 5 000-sample cap.
- **Threads**: 1 and 6, pinned with `taskset` to one hardware thread per physical core, `OMP_NUM_THREADS=N OMP_PROC_BIND=true OMP_PLACES=cores`.
- **Snapshot, not a build artefact.** These tables describe one run on one machine. The cell files under `benchmark/bin/results/cells/` are gitignored, so a fresh clone cannot regenerate them without re-running the cells. Any single cell can be recomputed with the per-cell command below and the whole document regenerated from the cell store.

## What each row times

Every row is cumulative: it is timed **from the raw dataset to the algorithm's result**, not from an intermediate stage. The two exceptions are the query rows, which measure operations on an already-built tree and therefore exclude the build.

| row | what the timed region includes |
|---|---|
| `build` | KD-tree construction |
| `knn`, `radius` | query only, 1 000 queries against a pre-built tree (the stated exception) |
| `dbscan` | index build + clustering |
| `mst k` | index build + core distances + Borůvka (dual tree) |
| `mst_single k` | index build + core distances + Borůvka (single tree) |
| `dendrogram k` | build + core distances + Borůvka + single-linkage tree |
| `condensed k` | all of the above + condensed tree |
| `hdbscan k` | all of the above + flat cluster extraction |
| `kmeans`, `kmedoids` | from the raw samples, no tree |

`k` is the mutual-reachability k (FFCL's `k_nearest_neighbors`); the kNN and radius rows stay at k = 2. DBSCAN uses radius 0.5 and `min_samples` = 4, which matches the references' `min_pts` = 5 because FFCL's core test is strictly `size() > min_samples` and its buffer includes the query sample. HDBSCAN uses `min_cluster_size` = 20.

## 1-D

### 1 thread

| workload | n = 10000 |
|---|---|
| build | 0.621801 |
| knn | 0.275684 |
| radius | 6.61 |
| dbscan | 0.321172 |
| mst k=2 | 7.97 |
| mst k=5 | 9.07 |
| mst k=10 | 8.75 |
| dendrogram k=2 | 8.63 |
| dendrogram k=5 | 9.74 |
| dendrogram k=10 | 9.31 |
| condensed k=2 | 8.69 |
| condensed k=5 | 9.74 |
| condensed k=10 | 9.41 |
| hdbscan k=2 | 8.79 |
| hdbscan k=5 | 9.92 |
| hdbscan k=10 | 9.46 |
| kmeans | 2.62 |

### 6 threads

| workload | n = 10000 |
|---|---|
| build | 0.612198 |
| knn | 0.063957 |
| radius | 1.52 |
| dbscan | 0.397841 |
| mst k=2 | 3.88 |
| mst k=5 | 4.21 |
| mst k=10 | 3.94 |
| dendrogram k=2 | 4.53 |
| dendrogram k=5 | 4.55 |
| dendrogram k=10 | 4.41 |
| condensed k=2 | 4.62 |
| condensed k=5 | 4.63 |
| condensed k=10 | 4.43 |
| hdbscan k=2 | 4.64 |
| hdbscan k=5 | 4.74 |
| hdbscan k=10 | 4.46 |
| kmeans | 0.983659 |

## 2-D

### 1 thread

| workload | n = 10000 |
|---|---|
| build | 0.745475 |
| knn | 0.343097 |
| radius | 1.09 |
| dbscan | 1.79 |
| mst k=2 | 16.0 |
| mst k=5 | 16.6 |
| mst k=10 | 15.1 |
| dendrogram k=2 | 16.5 |
| dendrogram k=5 | 17.2 |
| dendrogram k=10 | 15.7 |
| condensed k=2 | 16.2 |
| condensed k=5 | 17.2 |
| condensed k=10 | 15.8 |
| hdbscan k=2 | 16.3 |
| hdbscan k=5 | 17.3 |
| hdbscan k=10 | 16.3 |
| kmeans | 2.91 |

### 6 threads

| workload | n = 10000 |
|---|---|
| build | 0.745642 |
| knn | 0.072732 |
| radius | 0.212125 |
| dbscan | 1.01 |
| mst k=2 | 5.41 |
| mst k=5 | 5.57 |
| mst k=10 | 5.44 |
| dendrogram k=2 | 6.12 |
| dendrogram k=5 | 6.28 |
| dendrogram k=10 | 6.17 |
| condensed k=2 | 6.17 |
| condensed k=5 | 6.40 |
| condensed k=10 | 6.24 |
| hdbscan k=2 | 6.34 |
| hdbscan k=5 | 6.35 |
| hdbscan k=10 | 6.16 |
| kmeans | 0.824907 |

## 3-D

### 1 thread

| workload | n = 10000 |
|---|---|
| build | 0.807060 |
| knn | 0.482804 |
| radius | 0.715372 |
| dbscan | 5.08 |
| mst k=2 | 28.2 |
| mst k=5 | 28.8 |
| mst k=10 | 26.0 |
| dendrogram k=2 | 29.0 |
| dendrogram k=5 | 29.3 |
| dendrogram k=10 | 26.6 |
| condensed k=2 | 29.7 |
| condensed k=5 | 29.7 |
| condensed k=10 | 26.6 |
| hdbscan k=2 | 29.0 |
| hdbscan k=5 | 29.7 |
| hdbscan k=10 | 26.7 |
| kmeans | 3.91 |

### 6 threads

| workload | n = 10000 |
|---|---|
| build | 0.790140 |
| knn | 0.129452 |
| radius | 0.129958 |
| dbscan | 2.94 |
| mst k=2 | 7.89 |
| mst k=5 | 7.95 |
| mst k=10 | 7.59 |
| dendrogram k=2 | 8.98 |
| dendrogram k=5 | 8.59 |
| dendrogram k=10 | 9.12 |
| condensed k=2 | 8.53 |
| condensed k=5 | 8.59 |
| condensed k=10 | 8.68 |
| hdbscan k=2 | 8.64 |
| hdbscan k=5 | 8.95 |
| hdbscan k=10 | 8.23 |
| kmeans | 1.14 |

## 4-D

### 1 thread

| workload | n = 10000 |
|---|---|
| build | 0.849186 |
| knn | 0.784117 |
| radius | 0.600411 |
| dbscan | 6.77 |
| mst k=2 | 57.6 |
| mst k=5 | 55.1 |
| mst k=10 | 49.6 |
| dendrogram k=2 | 58.4 |
| dendrogram k=5 | 55.4 |
| dendrogram k=10 | 51.0 |
| condensed k=2 | 59.4 |
| condensed k=5 | 56.7 |
| condensed k=10 | 51.1 |
| hdbscan k=2 | 59.2 |
| hdbscan k=5 | 55.9 |
| hdbscan k=10 | 49.8 |
| kmeans | 5.45 |

### 6 threads

| workload | n = 10000 |
|---|---|
| build | 0.826672 |
| knn | 0.155591 |
| radius | 0.108417 |
| dbscan | 2.92 |
| mst k=2 | 13.8 |
| mst k=5 | 13.7 |
| mst k=10 | 12.5 |
| dendrogram k=2 | 14.2 |
| dendrogram k=5 | 14.7 |
| dendrogram k=10 | 13.5 |
| condensed k=2 | 14.3 |
| condensed k=5 | 14.7 |
| condensed k=10 | 13.4 |
| hdbscan k=2 | 14.5 |
| hdbscan k=5 | 14.7 |
| hdbscan k=10 | 13.3 |
| kmeans | 1.25 |

## 10-D

### 1 thread

| workload | n = 10000 |
|---|---|
| build | 1.08 |
| knn | 14.7 |
| radius | 0.914931 |
| dbscan | 10.1 |
| mst k=2 | 654 |
| mst k=5 | 580 |
| mst k=10 | 491 |
| dendrogram k=2 | 656 |
| dendrogram k=5 | 580 |
| dendrogram k=10 | 492 |
| condensed k=2 | 657 |
| condensed k=5 | 583 |
| condensed k=10 | 492 |
| hdbscan k=2 | 655 |
| hdbscan k=5 | 581 |
| hdbscan k=10 | 493 |
| kmeans | 12.1 |

### 6 threads

| workload | n = 10000 |
|---|---|
| build | 1.08 |
| knn | 2.69 |
| radius | 0.162452 |
| dbscan | 4.18 |
| mst k=2 | 141 |
| mst k=5 | 125 |
| mst k=10 | 105 |
| dendrogram k=2 | 142 |
| dendrogram k=5 | 126 |
| dendrogram k=10 | 105 |
| condensed k=2 | 144 |
| condensed k=5 | 126 |
| condensed k=10 | 106 |
| hdbscan k=2 | 142 |
| hdbscan k=5 | 126 |
| hdbscan k=10 | 105 |
| kmeans | 2.73 |

## Capped rows, 5 000 samples

The single-tree MST is quadratic in the sample count and KMedoids builds a full distance matrix, so both are measured at 5 000 samples only. The single-tree MST is at k = 2.

### 1 thread

| dim | mst_single k=2 | kmedoids |
|---|---|---|
| 1 | 37.3 | 222 |
| 2 | 18.9 | 209 |
| 3 | 33.2 | 192 |
| 4 | 60.8 | 177 |
| 10 | 281 | 202 |

### 6 threads

| dim | mst_single k=2 | kmedoids |
|---|---|---|
| 1 | 37.2 | 78.6 |
| 2 | 18.1 | 71.0 |
| 3 | 31.7 | 69.9 |
| 4 | 58.5 | 69.9 |
| 10 | 239 | 67.1 |

## What this replaced

The old `ffcl_benchmark all` mode and the `BoruvkasRunner` ad-hoc driver were removed. `all` re-ran every workload in one process and wrote a single `ffcl.json`, so one slow row could not be re-measured without redoing the rest; `BoruvkasRunner` only existed to feed a comparison script that is gone. The per-cell CLI replaces both: one key, one file.

## Reproducing

```sh
# datasets, one directory per (samples, features) cell
for n in 10000 5000; do
  for d in 1 2 3 4 10; do
    FFCL_MAKE_MNIST=0 FFCL_N_SAMPLES=$n FFCL_N_FEATURES=$d \
      FFCL_DATASETS_ROOT=benchmark/bin/datasets_n${n}_${d}d \
      python3 benchmark/scripts/MakeClusteringDatasets.py
  done
done

cmake -B benchmark/build -DMODE=benchmark -DTHREADS_ENABLED=true . && cmake --build benchmark/build -j
./benchmark/scripts/run_cells.sh benchmark/build          # -> benchmark/bin/results/cells/
python3 benchmark/scripts/make_tables.py                 # -> benchmark/README.md
```

### Recomputing one cell

Every cell is independent. Copy its key from a table (the file name is the key) and run it alone; only that cell file is overwritten.

```sh
OMP_NUM_THREADS=1 OMP_PROC_BIND=true OMP_PLACES=cores \
  taskset -c 0 ./benchmark/build/ffcl_benchmark cell ffcl__hdbscan__k2__d2__n10000__t1__leaf33
python3 benchmark/scripts/make_tables.py
```

The key is `<library>__<algorithm>__k<k>__d<dim>__n<samples>__t<threads>__leaf<leaf>`. The file it writes is `benchmark/bin/results/cells/<key>.json`.
