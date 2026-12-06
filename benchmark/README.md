# FFCL benchmark

FFCL alone, in milliseconds. Every number is a pure function of the cell files under `benchmark/bin/results/cells/`, one file per table cell; `benchmark/scripts/make_tables.py` renders this document from them. The cross-library comparison lives in [`benchmark_references/README.md`](../benchmark_references/README.md).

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
| build | 0.582911 |
| knn | 0.290554 |
| radius | 3.90 |
| dbscan | 0.316718 |
| mst k=2 | 9.12 |
| mst k=5 | 9.97 |
| mst k=10 | 9.30 |
| dendrogram k=2 | 9.85 |
| dendrogram k=5 | 10.6 |
| dendrogram k=10 | 9.99 |
| condensed k=2 | 9.85 |
| condensed k=5 | 10.7 |
| condensed k=10 | 9.94 |
| hdbscan k=2 | 10.1 |
| hdbscan k=5 | 10.9 |
| hdbscan k=10 | 10.1 |
| kmeans | 2.69 |

### 6 threads

| workload | n = 10000 |
|---|---|
| build | 0.586374 |
| knn | 0.062811 |
| radius | 0.724019 |
| dbscan | 0.413177 |
| mst k=2 | 3.78 |
| mst k=5 | 3.96 |
| mst k=10 | 3.72 |
| dendrogram k=2 | 4.75 |
| dendrogram k=5 | 4.64 |
| dendrogram k=10 | 4.29 |
| condensed k=2 | 4.54 |
| condensed k=5 | 4.77 |
| condensed k=10 | 4.46 |
| hdbscan k=2 | 4.73 |
| hdbscan k=5 | 4.80 |
| hdbscan k=10 | 4.52 |
| kmeans | 0.778261 |

## 2-D

### 1 thread

| workload | n = 10000 |
|---|---|
| build | 0.700335 |
| knn | 0.345487 |
| radius | 1.14 |
| dbscan | 1.72 |
| mst k=2 | 15.9 |
| mst k=5 | 16.5 |
| mst k=10 | 15.1 |
| dendrogram k=2 | 16.5 |
| dendrogram k=5 | 17.2 |
| dendrogram k=10 | 15.7 |
| condensed k=2 | 16.6 |
| condensed k=5 | 17.1 |
| condensed k=10 | 15.7 |
| hdbscan k=2 | 16.7 |
| hdbscan k=5 | 17.3 |
| hdbscan k=10 | 15.8 |
| kmeans | 2.56 |

### 6 threads

| workload | n = 10000 |
|---|---|
| build | 0.660890 |
| knn | 0.073404 |
| radius | 0.228696 |
| dbscan | 0.919389 |
| mst k=2 | 5.40 |
| mst k=5 | 5.35 |
| mst k=10 | 5.39 |
| dendrogram k=2 | 6.07 |
| dendrogram k=5 | 6.13 |
| dendrogram k=10 | 6.26 |
| condensed k=2 | 5.97 |
| condensed k=5 | 6.09 |
| condensed k=10 | 6.35 |
| hdbscan k=2 | 6.42 |
| hdbscan k=5 | 6.09 |
| hdbscan k=10 | 6.20 |
| kmeans | 0.863383 |

## 3-D

### 1 thread

| workload | n = 10000 |
|---|---|
| build | 0.706395 |
| knn | 0.488768 |
| radius | 0.809732 |
| dbscan | 5.08 |
| mst k=2 | 29.4 |
| mst k=5 | 28.9 |
| mst k=10 | 25.8 |
| dendrogram k=2 | 29.9 |
| dendrogram k=5 | 29.3 |
| dendrogram k=10 | 26.5 |
| condensed k=2 | 30.2 |
| condensed k=5 | 29.4 |
| condensed k=10 | 26.3 |
| hdbscan k=2 | 30.2 |
| hdbscan k=5 | 29.6 |
| hdbscan k=10 | 26.5 |
| kmeans | 4.73 |

### 6 threads

| workload | n = 10000 |
|---|---|
| build | 0.695504 |
| knn | 0.100789 |
| radius | 0.142516 |
| dbscan | 2.94 |
| mst k=2 | 8.25 |
| mst k=5 | 7.78 |
| mst k=10 | 7.36 |
| dendrogram k=2 | 8.60 |
| dendrogram k=5 | 8.44 |
| dendrogram k=10 | 8.19 |
| condensed k=2 | 8.61 |
| condensed k=5 | 8.40 |
| condensed k=10 | 8.10 |
| hdbscan k=2 | 8.57 |
| hdbscan k=5 | 8.49 |
| hdbscan k=10 | 8.19 |
| kmeans | 1.04 |

## 4-D

### 1 thread

| workload | n = 10000 |
|---|---|
| build | 0.744544 |
| knn | 0.802636 |
| radius | 0.668637 |
| dbscan | 7.59 |
| mst k=2 | 58.4 |
| mst k=5 | 54.2 |
| mst k=10 | 49.3 |
| dendrogram k=2 | 59.5 |
| dendrogram k=5 | 55.3 |
| dendrogram k=10 | 49.0 |
| condensed k=2 | 59.0 |
| condensed k=5 | 55.0 |
| condensed k=10 | 49.2 |
| hdbscan k=2 | 59.8 |
| hdbscan k=5 | 55.1 |
| hdbscan k=10 | 49.1 |
| kmeans | 5.54 |

### 6 threads

| workload | n = 10000 |
|---|---|
| build | 0.737309 |
| knn | 0.210015 |
| radius | 0.129315 |
| dbscan | 2.91 |
| mst k=2 | 14.1 |
| mst k=5 | 15.0 |
| mst k=10 | 13.0 |
| dendrogram k=2 | 14.8 |
| dendrogram k=5 | 14.7 |
| dendrogram k=10 | 13.7 |
| condensed k=2 | 15.8 |
| condensed k=5 | 15.4 |
| condensed k=10 | 13.0 |
| hdbscan k=2 | 14.3 |
| hdbscan k=5 | 15.2 |
| hdbscan k=10 | 12.9 |
| kmeans | 1.41 |

## 10-D

### 1 thread

| workload | n = 10000 |
|---|---|
| build | 0.920937 |
| knn | 14.0 |
| radius | 0.931731 |
| dbscan | 10.2 |
| mst k=2 | 539 |
| mst k=5 | 494 |
| mst k=10 | 431 |
| dendrogram k=2 | 555 |
| dendrogram k=5 | 496 |
| dendrogram k=10 | 436 |
| condensed k=2 | 550 |
| condensed k=5 | 498 |
| condensed k=10 | 427 |
| hdbscan k=2 | 556 |
| hdbscan k=5 | 484 |
| hdbscan k=10 | 421 |
| kmeans | 13.5 |

### 6 threads

| workload | n = 10000 |
|---|---|
| build | 0.914401 |
| knn | 2.49 |
| radius | 0.165380 |
| dbscan | 4.08 |
| mst k=2 | 117 |
| mst k=5 | 102 |
| mst k=10 | 87.9 |
| dendrogram k=2 | 124 |
| dendrogram k=5 | 104 |
| dendrogram k=10 | 89.0 |
| condensed k=2 | 118 |
| condensed k=5 | 103 |
| condensed k=10 | 89.0 |
| hdbscan k=2 | 119 |
| hdbscan k=5 | 104 |
| hdbscan k=10 | 89.1 |
| kmeans | 2.80 |

## Capped rows, 5 000 samples

The single-tree MST is quadratic in the sample count and KMedoids builds a full distance matrix, so both are measured at 5 000 samples only. The single-tree MST is at k = 2.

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
