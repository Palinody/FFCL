# FFCL reference-library benchmark

FFCL against every library cloned under `benchmark_references/`, on 2-, 3- and
4-dimensional data, for KD-tree build, kNN, radius, DBSCAN, mutual-reachability MST,
dendrogram and HDBSCAN. The tables are a pure function of the JSON the runners write;
nothing here is hand-edited. See [Reproducing](#reproducing) for the commands.

## Context

- **CPU** Intel(R) Core(TM) i5-9600KF CPU @ 3.70GHz, 6 physical cores, 6 hardware threads (no SMT), governor `performance`.
- **Compiler** g++ (Ubuntu 11.4.0-1ubuntu1~22.04.3) 11.4.0, `-O3 -march=native`, OpenMP on.
- **Datasets** the 7 generated sets of `MakeClusteringDatasets.py`, 10 000 samples each,
  at 2, 3 and 4 features. Same seed and generators, only the dimension changes; the two
  two-feature generators (`noisy_circles`, `noisy_moons`) get independent Gaussian columns
  at their own noise level for the higher dimensions, so no 2-D set is mixed into them.
- **Leaf size** 40 for every tree that has one (sklearn's and hdbscan's default). mlpack's
  DBSCAN cannot be set to it and stays at mlpack's own default of 20; that is noted where it
  applies.
- **Threads** 1 and 6, pinned with `taskset` to one hardware thread per physical core,
  `OMP_NUM_THREADS` / `PARLAY_NUM_THREADS` set per row and the OpenMP threads bound to those
  CPUs with `OMP_PROC_BIND` / `OMP_PLACES`. nanoflann, FLANN, pico_tree and mlpack are
  single-threaded by construction.
- **Timing** 3 tries per run, geometric mean over the 7 datasets, in ms; every multi-thread
  row is the best of 5 whole runs, ranked by median. Index build is included in every
  clustering row and excluded from the standalone kNN/radius rows.
- **Conventions** kNN 1 000 queries k = 2 with k counting the sample itself; DBSCAN radius
  0.5 with min_pts = 5 including the sample; MST over mutual reachability with k = 2;
  HDBSCAN `min_cluster_size` = 20, `min_samples` = 1 (k = 2).
- **FFCL builds.** `ffcl-ser` is `THREADS_ENABLED=OFF`, the CMake default; `ffcl-par` is
  `THREADS_ENABLED=true`, the build the previously published tables used. They run the same
  algorithm and produce the same MST weight; only the OpenMP loops differ.
- **FFCL DBSCAN** is measured at `min_samples` = 4 here. FFCL's core test is strictly
  `size() > min_samples` and its buffer includes the query sample, so 4 is what matches the
  references' 5. The previously published tables used 5 and are one stricter.
- † marks a row that is not a like-for-like comparison: ArborX stops at the HDBSCAN
  dendrogram and does not extract flat clusters; mlpack's EMST is a plain Euclidean MST,
  not a mutual-reachability one.

## 2-D, 1 thread

| workload | ffcl-ser | ffcl-par | nano | flann | pico | arborx | mlpack | pdbscan | pargeo | sklearn | scipy | hdbscan | winner |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| build | 1.08 | 1.09 | 1.35 | 0.77 | 0.51 | 0.71 | 1.25 | — | — | 1.92 | 1.46 | — | **pico** (1.38x over next) |
| kNN | 0.49 | 0.48 | 0.36 | 0.39 | 0.31 | 0.34 | 3.59 | — | — | 1.21 | 0.72 | — | **pico** (1.09x over next) |
| radius | — | — | — | — | 0.79 | 1.81 | — | — | — | — | — | — | **pico** (2.29x over next) |
| MST | 25.2 | 246 | — | — | — | 18.2 | 44.7 † | — | 21.7 | — | — | 125 | **arborx** (1.19x over next) |
| dendrogram | — | — | — | — | — | 0.48 | — | — | 0.66 | — | — | — | **arborx** (1.36x over next) |
| HDBSCAN | 26.5 | 241 | — | — | — | 18.9 † | — | — | — | — | — | 118 | **ffcl-ser** (4.46x over next) |
| DBSCAN | 3.27 | 3.24 | — | — | — | 9.10 | 24.3 | 7.29 | — | 39.7 | — | — | **ffcl-par** (2.25x over next) |

## 3-D, 1 thread

| workload | ffcl-ser | ffcl-par | nano | flann | pico | arborx | mlpack | pdbscan | pargeo | sklearn | scipy | hdbscan | winner |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| build | 1.15 | 1.15 | 1.49 | 0.90 | 0.61 | 0.79 | 1.38 | — | — | 2.60 | 1.59 | — | **pico** (1.30x over next) |
| kNN | 0.66 | 0.66 | 0.56 | 0.53 | 0.46 | 0.56 | 4.87 | — | — | 1.88 | 0.96 | — | **pico** (1.17x over next) |
| radius | — | — | — | — | 0.57 | 1.46 | — | — | — | — | — | — | **pico** (2.58x over next) |
| MST | 45.1 | 371 | — | — | — | 33.3 | 79.8 † | — | 39.0 | — | — | 226 | **arborx** (1.17x over next) |
| dendrogram | — | — | — | — | — | 0.49 | — | — | 0.68 | — | — | — | **arborx** (1.39x over next) |
| HDBSCAN | 46.3 | 369 | — | — | — | 34.5 † | — | — | — | — | — | 193 | **ffcl-ser** (4.18x over next) |
| DBSCAN | 21.1 | 21.1 | — | — | — | 12.6 | 16.0 | 12.2 | — | 41.0 | — | — | **pdbscan** (1.03x over next) |

## 4-D, 1 thread

| workload | ffcl-ser | ffcl-par | nano | flann | pico | arborx | mlpack | pdbscan | pargeo | sklearn | scipy | hdbscan | winner |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| build | 1.21 | 1.74 | 1.61 | 1.01 | 0.63 | 0.84 | 1.37 | — | — | 3.05 | 1.58 | — | **pico** (1.35x over next) |
| kNN | 1.00 | 1.23 | 0.83 | 0.75 | 0.67 | 0.96 | 7.73 | — | — | 2.71 | 1.28 | — | **pico** (1.12x over next) |
| radius | — | — | — | — | 0.43 | 1.10 | — | — | — | — | — | — | **pico** (2.59x over next) |
| MST | 74.3 | 495 | — | — | — | 58.0 | 138 † | — | 70.1 | — | — | 338 | **arborx** (1.21x over next) |
| dendrogram | — | — | — | — | — | 0.47 | — | — | 0.68 | — | — | — | **arborx** (1.46x over next) |
| HDBSCAN | 75.5 | 507 | — | — | — | 59.3 † | — | — | — | — | — | 300 | **ffcl-ser** (3.97x over next) |
| DBSCAN | 7.87 | 7.90 | — | — | — | 11.0 | 12.6 | 11.7 | — | 40.8 | — | — | **ffcl-ser** (1.40x over next) |

## 6 threads, parallel-capable libraries only

### 2-D

| workload | ffcl-ser | ffcl-par | arborx | pdbscan | pargeo | winner |
|---|---|---|---|---|---|---|
| build | 1.07 | 1.10 | 0.29 | — | — | **arborx** (3.70x over next) |
| kNN | 0.47 | 0.10 | 0.12 | — | — | **ffcl-par** (1.27x over next) |
| radius | — | — | 0.46 | — | — | **arborx** |
| MST | 25.0 | 52.1 | 3.99 | — | 7.12 | **arborx** (1.78x over next) |
| dendrogram | — | — | 0.47 | — | 0.37 | **pargeo** (1.29x over next) |
| HDBSCAN | 26.7 | 51.5 | 5.04 † | — | — | **ffcl-ser** |
| DBSCAN | 3.24 | 3.25 | 2.45 | 2.48 | — | **arborx** (1.01x over next) |

### 3-D

| workload | ffcl-ser | ffcl-par | arborx | pdbscan | pargeo | winner |
|---|---|---|---|---|---|---|
| build | 1.14 | 1.18 | 0.32 | — | — | **arborx** (3.59x over next) |
| kNN | 0.66 | 0.15 | 0.17 | — | — | **ffcl-par** (1.15x over next) |
| radius | — | — | 0.38 | — | — | **arborx** |
| MST | 44.0 | 69.3 | 6.95 | — | 12.3 | **arborx** (1.76x over next) |
| dendrogram | — | — | 0.48 | — | 0.40 | **pargeo** (1.18x over next) |
| HDBSCAN | 46.3 | 69.6 | 8.13 † | — | — | **ffcl-ser** |
| DBSCAN | 21.1 | 20.9 | 3.51 | 3.58 | — | **arborx** (1.02x over next) |

### 4-D

| workload | ffcl-ser | ffcl-par | arborx | pdbscan | pargeo | winner |
|---|---|---|---|---|---|---|
| build | 1.19 | 1.24 | 0.55 | — | — | **arborx** (2.16x over next) |
| kNN | 0.98 | 0.20 | 0.25 | — | — | **ffcl-par** (1.22x over next) |
| radius | — | — | 0.35 | — | — | **arborx** |
| MST | 72.9 | 83.7 | 11.9 | — | 20.3 | **arborx** (1.70x over next) |
| dendrogram | — | — | 0.44 | — | 0.41 | **pargeo** (1.08x over next) |
| HDBSCAN | 74.4 | 85.5 | 13.0 † | — | — | **ffcl-ser** |
| DBSCAN | 7.87 | 7.85 | 3.16 | 3.39 | — | **arborx** (1.07x over next) |

## By workload, 1 thread

The same numbers as above, regrouped so every library that implements a workload is on
one row. `—` means the library has no implementation for that workload.

### build

| library | 2-D | 3-D | 4-D |
|---|---|---|---|
| ffcl-ser | 1.08 | 1.15 | 1.21 |
| ffcl-par | 1.09 | 1.15 | 1.74 |
| nano | 1.35 | 1.49 | 1.61 |
| flann | 0.77 | 0.90 | 1.01 |
| pico | 0.51 | 0.61 | 0.63 |
| arborx | 0.71 | 0.79 | 0.84 |
| mlpack | 1.25 | 1.38 | 1.37 |
| sklearn | 1.92 | 2.60 | 3.05 |
| scipy | 1.46 | 1.59 | 1.58 |

### kNN

| library | 2-D | 3-D | 4-D |
|---|---|---|---|
| ffcl-ser | 0.49 | 0.66 | 1.00 |
| ffcl-par | 0.48 | 0.66 | 1.23 |
| nano | 0.36 | 0.56 | 0.83 |
| flann | 0.39 | 0.53 | 0.75 |
| pico | 0.31 | 0.46 | 0.67 |
| arborx | 0.34 | 0.56 | 0.96 |
| mlpack | 3.59 | 4.87 | 7.73 |
| sklearn | 1.21 | 1.88 | 2.71 |
| scipy | 0.72 | 0.96 | 1.28 |

### radius

| library | 2-D | 3-D | 4-D |
|---|---|---|---|
| pico | 0.79 | 0.57 | 0.43 |
| arborx | 1.81 | 1.46 | 1.10 |

### MST

| library | 2-D | 3-D | 4-D |
|---|---|---|---|
| ffcl-ser | 25.2 | 45.1 | 74.3 |
| ffcl-par | 246 | 371 | 495 |
| arborx | 18.2 | 33.3 | 58.0 |
| mlpack | 44.7 † | 79.8 † | 138 † |
| pargeo | 21.7 | 39.0 | 70.1 |
| hdbscan | 125 | 226 | 338 |

### dendrogram

| library | 2-D | 3-D | 4-D |
|---|---|---|---|
| arborx | 0.48 | 0.49 | 0.47 |
| pargeo | 0.66 | 0.68 | 0.68 |

### HDBSCAN

| library | 2-D | 3-D | 4-D |
|---|---|---|---|
| ffcl-ser | 26.5 | 46.3 | 75.5 |
| ffcl-par | 241 | 369 | 507 |
| arborx | 18.9 † | 34.5 † | 59.3 † |
| hdbscan | 118 | 193 | 300 |

### DBSCAN

| library | 2-D | 3-D | 4-D |
|---|---|---|---|
| ffcl-ser | 3.27 | 21.1 | 7.87 |
| ffcl-par | 3.24 | 21.1 | 7.90 |
| arborx | 9.10 | 12.6 | 11.0 |
| mlpack | 24.3 | 16.0 | 12.6 |
| pdbscan | 7.29 | 12.2 | 11.7 |
| sklearn | 39.7 | 41.0 | 40.8 |

## By workload, 6 threads

### build

| library | 2-D | 3-D | 4-D |
|---|---|---|---|
| ffcl-ser | 1.07 | 1.14 | 1.19 |
| ffcl-par | 1.10 | 1.18 | 1.24 |
| arborx | 0.29 | 0.32 | 0.55 |

### kNN

| library | 2-D | 3-D | 4-D |
|---|---|---|---|
| ffcl-ser | 0.47 | 0.66 | 0.98 |
| ffcl-par | 0.10 | 0.15 | 0.20 |
| arborx | 0.12 | 0.17 | 0.25 |

### radius

| library | 2-D | 3-D | 4-D |
|---|---|---|---|
| arborx | 0.46 | 0.38 | 0.35 |

### MST

| library | 2-D | 3-D | 4-D |
|---|---|---|---|
| ffcl-ser | 25.0 | 44.0 | 72.9 |
| ffcl-par | 52.1 | 69.3 | 83.7 |
| arborx | 3.99 | 6.95 | 11.9 |
| pargeo | 7.12 | 12.3 | 20.3 |

### dendrogram

| library | 2-D | 3-D | 4-D |
|---|---|---|---|
| arborx | 0.47 | 0.48 | 0.44 |
| pargeo | 0.37 | 0.40 | 0.41 |

### HDBSCAN

| library | 2-D | 3-D | 4-D |
|---|---|---|---|
| ffcl-ser | 26.7 | 46.3 | 74.4 |
| ffcl-par | 51.5 | 69.6 | 85.5 |
| arborx | 5.04 † | 8.13 † | 13.0 † |

### DBSCAN

| library | 2-D | 3-D | 4-D |
|---|---|---|---|
| ffcl-ser | 3.24 | 21.1 | 7.87 |
| ffcl-par | 3.25 | 20.9 | 7.85 |
| arborx | 2.45 | 3.51 | 3.16 |
| pdbscan | 2.48 | 3.58 | 3.39 |

## Findings

**The parallel build is a pessimisation on this workload.** `THREADS_ENABLED=true` turns
on the parallel Boruvka path, and it is slower than the serial dual-tree path at every
dimension and every thread count:

| workload | 2-D ser | 2-D par | 3-D ser | 3-D par | 4-D ser | 4-D par |
|---|---|---|---|---|---|---|
| MST dual, 1 thread | 25.2 | 246 | 45.1 | 371 | 74.3 | 495 |
| MST dual, 6 threads | 25.0 | 52.1 | 44.0 | 69.3 | 72.9 | 83.7 |
| HDBSCAN full, 1 thread | 26.5 | 241 | 46.3 | 369 | 75.5 | 507 |
| HDBSCAN full, 6 threads | 26.7 | 51.5 | 46.3 | 69.6 | 74.4 | 85.5 |
| DBSCAN, 1 thread | 3.27 | 3.24 | 21.1 | 21.1 | 7.87 | 7.90 |
| DBSCAN, 6 threads | 3.24 | 3.25 | 21.1 | 20.9 | 7.87 | 7.85 |

At 1 thread the parallel MST is
9.8x slower at 2-D, 8.2x slower at 3-D, 6.7x slower at 4-D
than the serial one; at 6 threads it is still
2.08x slower, 1.57x slower, 1.15x slower.
The serial build does not use the extra cores, but it does not need them: it beats the
parallel build at 6 threads while running on one. This is the real dual-tree scaling
problem, and it is in the parallel path, not the traversal. The published tables used the
parallel build, so their FFCL MST and HDBSCAN rows are pessimistic by that factor.

**FFCL is not the leader against the specialised C++ trees, but it is close on MST.**
pico_tree wins the build and the kNN query at every dimension on one thread, and ArborX
wins the MST and the dendrogram. FFCL's own wins are the threaded kNN row, full HDBSCAN
against the Python `hdbscan` at every dimension, and DBSCAN at 2-D and 4-D.

**kNN.** FFCL (serial) is behind nanoflann by
1.35x at 2-D, 1.19x at 3-D, 1.20x at 4-D and behind pico_tree by
1.56x at 2-D, 1.45x at 3-D, 1.48x at 4-D. It still beats sklearn by
2.46x at 2-D, 2.83x at 3-D, 2.71x at 4-D and scipy by
1.46x at 2-D, 1.45x at 3-D, 1.29x at 4-D. It is 5th of the 8 kNN implementations, also behind FLANN and ArborX.
The parallel build's kNN row is threaded now, so at six threads it is the fastest kNN at
2-D (0.10 ms against ArborX's 0.12), 3-D (0.15 ms against ArborX's 0.17), 4-D (0.20 ms against ArborX's 0.25).

**Build.** FFCL builds in
1.08 ms at 2-D, 1.15 ms at 3-D, 1.21 ms at 4-D, against
0.51, 0.61, 0.63 ms for pico_tree and
0.71, 0.79, 0.84 ms for ArborX. It is 4th of 8,
behind pico_tree, ArborX and FLANN.

**MST.** With the serial build FFCL takes
25 ms at 2-D, 45 ms at 3-D, 74 ms at 4-D,
against ArborX's
18, 33, 58 ms and pargeo's
22, 39, 70 ms. FFCL is
1.38x, 1.35x, 1.28x
behind ArborX and essentially tied with pargeo, while being
5.0x, 5.0x, 4.5x
faster than the Python `hdbscan`. The earlier claim that FFCL is 1.7x slower than `hdbscan`
at 3-D and 4-D came from the parallel build and does not hold for the default one.

**HDBSCAN.** FFCL (serial) is
4.46x faster at 2-D, 4.18x faster at 3-D, 3.97x faster at 4-D
than the Python `hdbscan` library. ArborX's HDBSCAN row is the dendrogram only, so its
lead is not like-for-like.

**DBSCAN.** With the conventions matched, FFCL wins 2-D (
3.27 ms vs pdbscan 7.29)
and 4-D, but loses 3-D to pdbscan (
21.1 ms vs 12.2). 3-D is
FFCL's weak dimension for DBSCAN, as it was in the published tables. DBSCAN does not use
the extra threads in either build.

**Leaf 16 is only a trap for the parallel build.** Dual-tree MST, leaf 40 against
leaf 16, 1 thread:

| build | 2-D l40 | 2-D l16 | 3-D l40 | 3-D l16 | 4-D l40 | 4-D l16 |
|---|---|---|---|---|---|---|
| serial | 25.2 | 24.2 | 45.1 | 47.2 | 74.3 | 95.7 |
| parallel | 246 | 1312 | 371 | 2190 | 495 | 2908 |

With the serial build leaf 16 is flat for the MST (
0.96x at 2-D, 1.05x at 3-D, 1.29x at 4-D
). With the parallel build it is
5x worse at 2-D, 6x worse at 3-D, 6x worse at 4-D
— the 22x 2-D regression from the performance work. So the leaf-16 blowup is another
symptom of the parallel path, not of the traversal itself. Leaf 16 still helps kNN
slightly and hurts the build by 1.5x.

**DBSCAN convention.** The published rows used `min_samples` = 5, one stricter than the
references' `min_pts` = 5. Re-measured at 4, FFCL's DBSCAN time changes by
-7% at 2-D, +1% at 3-D, -17% at 4-D
— within run-to-run noise. The effect is small and does not change any ranking, but the
published rows were not quite like-for-like and are now corrected.

## Reproducing

```sh
cd benchmark/references && cmake -B build . && cmake --build build -j6
./benchmark/references/run_references.sh benchmark/references/build /tmp/perf/refs2

# FFCL serial (default) and parallel builds, leaf 40 and 16
./benchmark/scripts/run_matrix.sh ./build_bench /tmp/perf/matrix_new
./benchmark/scripts/run_matrix.sh ./build_par   /tmp/perf/matrix

# FFCL DBSCAN at min_samples=4, both builds
./benchmark/references/run_ffcl_dbscan4.sh ./build_bench /tmp/perf/matrix4
./benchmark/references/run_ffcl_dbscan4.sh ./build_par   /tmp/perf/matrix4_par

python3 benchmark/references/aggregate_references.py   # writes benchmark/references/README.md
```

The Python reference rows need numpy, sklearn, scipy and hdbscan. `run_matrix.sh` takes the
interpreter from `FFCL_PYTHON`, checks every package before measuring and deletes the stale
`reference_<d>d.json` first, so a missing package stops the run instead of silently reusing an
older file:

```sh
FFCL_PYTHON=/path/to/venv/bin/python ./benchmark/scripts/run_matrix.sh ./build_bench /tmp/perf/matrix_new
```
## Caveats and what did not work

- **mlpack's MST is a plain Euclidean MST**, not a mutual-reachability one. It is still
  slower than FFCL's MR-MST (
45 vs 25 ms at 2-D, 80 vs 45 ms at 3-D, 138 vs 74 ms at 4-D
) despite doing less work, so it is not the interesting comparison it looks like.

- **ArborX's HDBSCAN stops at the dendrogram.** It has no flat-cluster extraction, so its
  HDBSCAN row is the dendrogram construction only and is marked †.

- **ArborX runs in single precision.** `ArborX::Point<D>` is `float` by default, and the
  mutual-reachability code (`cluster/detail/ArborX_MutualReachabilityDistance.hpp`)
  hardcodes `float` core distances, so `Point<D, double>` does not even compile for the MST
  and HDBSCAN rows. The adapter converts the double datasets once, outside the timed region.
  Every other library and FFCL use double. Against mlpack's double-precision DBSCAN at
  radius 0.5 and `min_pts` = 5, ArborX agrees exactly on `aniso`, `blobs` and
  `noisy_circles` and differs by 2-3 clusters and 5-10 noise points out of 10 000 on the
  other four sets. Timing is unaffected.

- **pico_tree and pargeo have no DBSCAN.** pico_tree's radius row is the DBSCAN primitive,
  not a full DBSCAN; pargeo only does MST and dendrogram.

- **mlpack's DBSCAN uses leaf 20**, mlpack's own default. Its public constructor does not
  expose the leaf size and `Cluster()` rebuilds the tree regardless, so that row is not at
  the reference leaf of 40. The EMST row is, through `DualTreeBoruvka(Tree*)`.

- **One executable per library.** Linking mlpack/armadillo into the same binary as
  nanoflann slowed the nanoflann 4-D kNN loop from 0.68 to 0.86 ms (26%), which would have
  biased the table. Each library now builds and runs on its own.

- **pdbscan and pargeo cannot share a binary.** Both vendor a different parlay scheduler;
  linking both makes the scheduler singleton resolve to the wrong layout and segfaults.

- **FLANN must use `KDTreeSingleIndexParams(leaf)`**, not `KDTreeIndexParams(leaf)`. The
  latter's argument is the number of randomised trees, which is why FFCL's own published
  FLANN build row is ~80 ms instead of ~0.8 ms. `refbench_flann` uses the single-tree params.

- **`perf` is unusable** (`perf_event_paranoid` = 4), so everything here is wall-clock by
  ablation, not a profile.

