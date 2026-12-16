# FFCL benchmark

FFCL alone, in milliseconds. Every number is a pure function of the cell files under `benchmark/bin/results/cells/`, one file per table cell; `benchmark/scripts/make_tables.py` renders this document from them. The cross-library comparison lives in [`benchmark_references/README.md`](../benchmark_references/README.md).

## How to read this

- **Machine**: Intel(R) Core(TM) i9-9900KF CPU @ 3.60GHz, 8 physical cores, 16 hardware threads (SMT on), governor `performance`.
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
| build | 0.544919 |
| knn | 0.260553 |
| radius | 3.96 |
| dbscan | 0.356773 |
| mst k=2 | 8.21 |
| mst k=5 | 8.82 |
| mst k=10 | 8.25 |
| dendrogram k=2 | 8.77 |
| dendrogram k=5 | 9.58 |
| dendrogram k=10 | 8.91 |
| condensed k=2 | 8.78 |
| condensed k=5 | 9.57 |
| condensed k=10 | 8.92 |
| hdbscan k=2 | 9.06 |
| hdbscan k=5 | 9.87 |
| hdbscan k=10 | 9.20 |
| kmeans | 2.64 |

### 6 threads

| workload | n = 10000 |
|---|---|
| build | 0.511686 |
| knn | 0.056623 |
| radius | 0.699960 |
| dbscan | 0.398243 |
| mst k=2 | 3.57 |
| mst k=5 | 3.83 |
| mst k=10 | 3.42 |
| dendrogram k=2 | 4.33 |
| dendrogram k=5 | 4.26 |
| dendrogram k=10 | 4.01 |
| condensed k=2 | 4.24 |
| condensed k=5 | 4.51 |
| condensed k=10 | 4.20 |
| hdbscan k=2 | 4.49 |
| hdbscan k=5 | 4.76 |
| hdbscan k=10 | 4.41 |
| kmeans | 0.715305 |

## 2-D

### 1 thread

| workload | n = 10000 |
|---|---|
| build | 0.611052 |
| knn | 0.344085 |
| radius | 1.07 |
| dbscan | 1.78 |
| mst k=2 | 15.1 |
| mst k=5 | 15.7 |
| mst k=10 | 14.5 |
| dendrogram k=2 | 15.9 |
| dendrogram k=5 | 16.7 |
| dendrogram k=10 | 15.5 |
| condensed k=2 | 16.3 |
| condensed k=5 | 16.7 |
| condensed k=10 | 15.5 |
| hdbscan k=2 | 16.2 |
| hdbscan k=5 | 17.0 |
| hdbscan k=10 | 15.8 |
| kmeans | 3.56 |

### 6 threads

| workload | n = 10000 |
|---|---|
| build | 0.577496 |
| knn | 0.071621 |
| radius | 0.186882 |
| dbscan | 0.921345 |
| mst k=2 | 4.86 |
| mst k=5 | 4.99 |
| mst k=10 | 4.68 |
| dendrogram k=2 | 5.50 |
| dendrogram k=5 | 5.53 |
| dendrogram k=10 | 5.28 |
| condensed k=2 | 5.52 |
| condensed k=5 | 5.75 |
| condensed k=10 | 5.37 |
| hdbscan k=2 | 5.95 |
| hdbscan k=5 | 5.98 |
| hdbscan k=10 | 5.56 |
| kmeans | 0.909095 |

## 3-D

### 1 thread

| workload | n = 10000 |
|---|---|
| build | 0.648885 |
| knn | 0.566031 |
| radius | 0.792224 |
| dbscan | 4.50 |
| mst k=2 | 30.5 |
| mst k=5 | 29.4 |
| mst k=10 | 27.1 |
| dendrogram k=2 | 31.6 |
| dendrogram k=5 | 30.3 |
| dendrogram k=10 | 27.9 |
| condensed k=2 | 31.5 |
| condensed k=5 | 30.3 |
| condensed k=10 | 28.0 |
| hdbscan k=2 | 31.9 |
| hdbscan k=5 | 31.4 |
| hdbscan k=10 | 28.3 |
| kmeans | 5.59 |

### 6 threads

| workload | n = 10000 |
|---|---|
| build | 0.617318 |
| knn | 0.111067 |
| radius | 0.140240 |
| dbscan | 2.49 |
| mst k=2 | 7.84 |
| mst k=5 | 7.60 |
| mst k=10 | 7.21 |
| dendrogram k=2 | 8.50 |
| dendrogram k=5 | 8.14 |
| dendrogram k=10 | 7.85 |
| condensed k=2 | 8.46 |
| condensed k=5 | 8.27 |
| condensed k=10 | 7.83 |
| hdbscan k=2 | 8.71 |
| hdbscan k=5 | 8.54 |
| hdbscan k=10 | 7.97 |
| kmeans | 1.17 |

## 4-D

### 1 thread

| workload | n = 10000 |
|---|---|
| build | 0.688816 |
| knn | 0.916797 |
| radius | 0.659442 |
| dbscan | 6.78 |
| mst k=2 | 55.8 |
| mst k=5 | 52.3 |
| mst k=10 | 48.0 |
| dendrogram k=2 | 56.5 |
| dendrogram k=5 | 52.7 |
| dendrogram k=10 | 48.9 |
| condensed k=2 | 55.9 |
| condensed k=5 | 52.7 |
| condensed k=10 | 49.0 |
| hdbscan k=2 | 56.3 |
| hdbscan k=5 | 53.1 |
| hdbscan k=10 | 49.0 |
| kmeans | 7.77 |

### 6 threads

| workload | n = 10000 |
|---|---|
| build | 0.654094 |
| knn | 0.174450 |
| radius | 0.115771 |
| dbscan | 2.50 |
| mst k=2 | 12.6 |
| mst k=5 | 12.0 |
| mst k=10 | 10.9 |
| dendrogram k=2 | 13.3 |
| dendrogram k=5 | 12.7 |
| dendrogram k=10 | 11.5 |
| condensed k=2 | 13.2 |
| condensed k=5 | 12.7 |
| condensed k=10 | 11.5 |
| hdbscan k=2 | 13.5 |
| hdbscan k=5 | 12.9 |
| hdbscan k=10 | 11.7 |
| kmeans | 1.49 |

## 10-D

### 1 thread

| workload | n = 10000 |
|---|---|
| build | 0.878515 |
| knn | 14.2 |
| radius | 0.885107 |
| dbscan | 9.58 |
| mst k=2 | 516 |
| mst k=5 | 466 |
| mst k=10 | 414 |
| dendrogram k=2 | 513 |
| dendrogram k=5 | 461 |
| dendrogram k=10 | 413 |
| condensed k=2 | 515 |
| condensed k=5 | 467 |
| condensed k=10 | 419 |
| hdbscan k=2 | 515 |
| hdbscan k=5 | 464 |
| hdbscan k=10 | 412 |
| kmeans | 12.9 |

### 6 threads

| workload | n = 10000 |
|---|---|
| build | 0.864045 |
| knn | 2.53 |
| radius | 0.154933 |
| dbscan | 3.55 |
| mst k=2 | 106 |
| mst k=5 | 93.5 |
| mst k=10 | 81.7 |
| dendrogram k=2 | 107 |
| dendrogram k=5 | 94.2 |
| dendrogram k=10 | 82.5 |
| condensed k=2 | 107 |
| condensed k=5 | 94.1 |
| condensed k=10 | 82.5 |
| hdbscan k=2 | 107 |
| hdbscan k=5 | 94.1 |
| hdbscan k=10 | 82.5 |
| kmeans | 2.66 |

## Capped rows, 5 000 samples

The single-tree MST is quadratic in the sample count and KMedoids builds a full distance matrix, so both are measured at 5 000 samples only. The single-tree MST is at k = 2.

### 1 thread

| dim | mst_single k=2 | kmedoids |
|---|---|---|
| 1 | 26.1 | 233 |
| 2 | 16.3 | 207 |
| 3 | 38.2 | 200 |
| 4 | 65.4 | 209 |
| 10 | 267 | 215 |

### 6 threads

| dim | mst_single k=2 | kmedoids |
|---|---|---|
| 1 | 24.4 | 73.1 |
| 2 | 15.2 | 70.3 |
| 3 | 35.0 | 68.7 |
| 4 | 59.3 | 66.0 |
| 10 | 218 | 65.5 |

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
