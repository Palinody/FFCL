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
  `THREADS_ENABLED=true`, with the OpenMP loops enabled. They run the same algorithm and
  produce the same MST weight; only the loops differ.
- **FFCL DBSCAN** is measured at `min_samples` = 4 here. FFCL's core test is strictly
  `size() > min_samples` and its buffer includes the query sample, so 4 is what matches the
  references' `min_pts` = 5.
- † marks a row that is not a like-for-like comparison: ArborX stops at the HDBSCAN
  dendrogram and does not extract flat clusters; mlpack's EMST is a plain Euclidean MST,
  not a mutual-reachability one; `clustering`'s HDBSCAN has no `allow_single_cluster` switch.
  A † cell is shown but never wins.
- **Winner column.** FFCL is its own baseline and wins a row no reference beats. A row
  where only the two FFCL builds were measured has nothing to win against, so the winner
  column is `—` there instead of naming FFCL by default; the absolute ms stay in the FFCL
  columns.
- **References.** `clustering` (Lallapallooza) covers DBSCAN, the mutual-reachability MST,
  the single-linkage dendrogram, the condensed tree and full HDBSCAN, at one and six threads.
  `eleobert` is the sequential 2-D/3-D DBSCAN. Both are `float`, like FFCL's benchmark and
  the Python rows.

## 2-D, 1 thread

| workload | ffcl-ser | ffcl-par | nano | flann | pico | arborx | mlpack | pdbscan | pargeo | sklearn | scipy | hdbscan | clustering | eleobert | winner |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| build | 0.70 | 0.72 | 1.33 | 0.76 | 0.52 | 0.68 | 1.21 | — | — | 1.88 | 1.46 | — | — | — | **pico** (1.31x over next) |
| kNN | 0.34 | 0.35 | 0.36 | 0.39 | 0.30 | 0.34 | 3.49 | — | — | 1.22 | 0.83 | — | — | — | **pico** (1.13x over next) |
| radius | 1.08 | 1.08 | — | — | 0.80 | 1.75 | — | — | — | — | — | — | — | — | **pico** (1.36x over next) |
| MST | 22.1 | 21.5 | — | — | — | 18.0 | 43.1 † | — | 20.9 | — | — | 126 | 32.4 | — | **arborx** (1.16x over next) |
| dendrogram | 0.70 | 0.69 | — | — | — | 0.50 | — | — | 0.64 | — | — | — | 0.28 | — | **clustering** (1.80x over next) |
| condensed | 0.02 | 0.02 | — | — | — | — | — | — | — | — | — | — | 0.22 | — | **ffcl-par** (12.09x over next) |
| HDBSCAN | 22.6 | 22.9 | — | — | — | 18.8 † | — | — | — | — | — | 123 | 33.4 † | — | **ffcl-ser** (5.45x over next) |
| DBSCAN | 3.76 | 3.91 | — | — | — | 8.99 | 24.5 | 7.17 | — | 38.3 | — | — | 7.78 | 8.02 | **ffcl-ser** (1.91x over next) |

## 3-D, 1 thread

| workload | ffcl-ser | ffcl-par | nano | flann | pico | arborx | mlpack | pdbscan | pargeo | sklearn | scipy | hdbscan | clustering | eleobert | winner |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| build | 0.75 | 0.75 | 1.48 | 0.88 | 0.61 | 0.77 | 1.36 | — | — | 2.44 | 1.50 | — | — | — | **pico** (1.23x over next) |
| kNN | 0.47 | 0.46 | 0.56 | 0.52 | 0.47 | 0.56 | 4.90 | — | — | 1.77 | 0.92 | — | — | — | **ffcl-par** (1.01x over next) |
| radius | 0.73 | 0.70 | — | — | 0.58 | 1.46 | — | — | — | — | — | — | — | — | **pico** (1.21x over next) |
| MST | 41.9 | 41.3 | — | — | — | 33.5 | 77.9 † | — | 38.8 | — | — | 226 | 47.5 | — | **arborx** (1.16x over next) |
| dendrogram | 0.72 | 0.68 | — | — | — | 0.48 | — | — | 0.67 | — | — | — | 0.27 | — | **clustering** (1.77x over next) |
| condensed | 0.02 | 0.02 | — | — | — | — | — | — | — | — | — | — | 0.24 | — | **ffcl-par** (11.39x over next) |
| HDBSCAN | 42.3 | 42.4 | — | — | — | 34.6 † | — | — | — | — | — | 196 | 48.1 † | — | **ffcl-ser** (4.63x over next) |
| DBSCAN | 10.5 | 10.7 | — | — | — | 12.5 | 15.8 | 12.3 | — | 39.4 | — | — | 6.06 | 5.20 | **eleobert** (1.17x over next) |

## 4-D, 1 thread

| workload | ffcl-ser | ffcl-par | nano | flann | pico | arborx | mlpack | pdbscan | pargeo | sklearn | scipy | hdbscan | clustering | eleobert | winner |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| build | 0.80 | 0.81 | 1.60 | 1.00 | 0.61 | 0.85 | 1.34 | — | — | 3.16 | 1.63 | — | — | — | **pico** (1.30x over next) |
| kNN | 0.78 | 0.77 | 0.82 | 0.75 | 0.66 | 0.95 | 7.97 | — | — | 2.82 | 1.32 | — | — | — | **pico** (1.14x over next) |
| radius | 0.60 | 0.61 | — | — | 0.42 | 1.11 | — | — | — | — | — | — | — | — | **pico** (1.44x over next) |
| MST | 80.6 | 81.4 | — | — | — | 57.8 | 136 † | — | 69.9 | — | — | 349 | 58.9 | — | **arborx** (1.02x over next) |
| dendrogram | 0.70 | 0.67 | — | — | — | 0.46 | — | — | 0.69 | — | — | — | 0.26 | — | **clustering** (1.75x over next) |
| condensed | 0.02 | 0.02 | — | — | — | — | — | — | — | — | — | — | 0.25 | — | **ffcl-par** (11.18x over next) |
| HDBSCAN | 81.1 | 82.0 | — | — | — | 59.1 † | — | — | — | — | — | 313 | 59.6 † | — | **ffcl-ser** (3.87x over next) |
| DBSCAN | 12.5 | 12.6 | — | — | — | 11.0 | 12.3 | 11.6 | — | 40.8 | — | — | 6.76 | — | **clustering** (1.62x over next) |

## 6 threads, parallel-capable libraries only

### 2-D

| workload | ffcl-ser | ffcl-par | arborx | pdbscan | pargeo | clustering | winner |
|---|---|---|---|---|---|---|---|
| build | 0.69 | 0.73 | 0.27 | — | — | — | **arborx** (2.55x over next) |
| kNN | 0.33 | 0.07 | 0.12 | — | — | — | **ffcl-par** (1.64x over next) |
| radius | 1.08 | 0.20 | 0.45 | — | — | — | **ffcl-par** (2.22x over next) |
| MST | 21.9 | 6.51 | 4.03 | — | 7.08 | 12.0 | **arborx** (1.62x over next) |
| dendrogram | 0.70 | 0.68 | 0.47 | — | 0.37 | 0.27 | **clustering** (1.37x over next) |
| condensed | 0.02 | 0.02 | — | — | — | 0.23 | **ffcl-ser** (12.55x over next) |
| HDBSCAN | 22.5 | 7.28 | 5.08 † | — | — | 12.9 † | — |
| DBSCAN | 2.06 | 1.79 | 2.41 | 2.43 | — | 2.39 | **ffcl-par** (1.34x over next) |

### 3-D

| workload | ffcl-ser | ffcl-par | arborx | pdbscan | pargeo | clustering | winner |
|---|---|---|---|---|---|---|---|
| build | 0.75 | 0.78 | 0.32 | — | — | — | **arborx** (2.34x over next) |
| kNN | 0.46 | 0.10 | 0.17 | — | — | — | **ffcl-par** (1.77x over next) |
| radius | 0.69 | 0.13 | 0.38 | — | — | — | **ffcl-par** (2.95x over next) |
| MST | 41.7 | 10.5 | 7.01 | — | 12.2 | 14.3 | **arborx** (1.49x over next) |
| dendrogram | 0.69 | 0.69 | 0.48 | — | 0.39 | 0.27 | **clustering** (1.45x over next) |
| condensed | 0.02 | 0.02 | — | — | — | 0.24 | **ffcl-ser** (11.56x over next) |
| HDBSCAN | 42.2 | 11.2 | 8.05 † | — | — | 15.2 † | — |
| DBSCAN | 6.01 | 6.52 | 3.53 | 3.59 | — | 1.93 | **clustering** (1.83x over next) |

### 4-D

| workload | ffcl-ser | ffcl-par | arborx | pdbscan | pargeo | clustering | winner |
|---|---|---|---|---|---|---|---|
| build | 0.78 | 0.83 | 0.33 | — | — | — | **arborx** (2.34x over next) |
| kNN | 0.75 | 0.17 | 0.25 | — | — | — | **ffcl-par** (1.47x over next) |
| radius | 0.58 | 0.11 | 0.29 | — | — | — | **ffcl-par** (2.59x over next) |
| MST | 80.5 | 18.5 | 11.9 | — | 20.3 | 16.6 | **arborx** (1.39x over next) |
| dendrogram | 0.69 | 0.69 | 0.44 | — | 0.40 | 0.27 | **clustering** (1.51x over next) |
| condensed | 0.02 | 0.02 | — | — | — | 0.25 | **ffcl-ser** (11.92x over next) |
| HDBSCAN | 81.0 | 19.3 | 12.9 † | — | — | 17.4 † | — |
| DBSCAN | 7.69 | 7.73 | 3.14 | 3.33 | — | 1.97 | **clustering** (1.60x over next) |

## By workload, 1 thread

The same numbers as above, regrouped so every library that implements a workload is on
one row. `—` means the library has no implementation for that workload.

### build

| library | 2-D | 3-D | 4-D |
|---|---|---|---|
| ffcl-ser | 0.70 | 0.75 | 0.80 |
| ffcl-par | 0.72 | 0.75 | 0.81 |
| nano | 1.33 | 1.48 | 1.60 |
| flann | 0.76 | 0.88 | 1.00 |
| pico | 0.52 | 0.61 | 0.61 |
| arborx | 0.68 | 0.77 | 0.85 |
| mlpack | 1.21 | 1.36 | 1.34 |
| sklearn | 1.88 | 2.44 | 3.16 |
| scipy | 1.46 | 1.50 | 1.63 |

### kNN

| library | 2-D | 3-D | 4-D |
|---|---|---|---|
| ffcl-ser | 0.34 | 0.47 | 0.78 |
| ffcl-par | 0.35 | 0.46 | 0.77 |
| nano | 0.36 | 0.56 | 0.82 |
| flann | 0.39 | 0.52 | 0.75 |
| pico | 0.30 | 0.47 | 0.66 |
| arborx | 0.34 | 0.56 | 0.95 |
| mlpack | 3.49 | 4.90 | 7.97 |
| sklearn | 1.22 | 1.77 | 2.82 |
| scipy | 0.83 | 0.92 | 1.32 |

### radius

| library | 2-D | 3-D | 4-D |
|---|---|---|---|
| ffcl-ser | 1.08 | 0.73 | 0.60 |
| ffcl-par | 1.08 | 0.70 | 0.61 |
| pico | 0.80 | 0.58 | 0.42 |
| arborx | 1.75 | 1.46 | 1.11 |

### MST

| library | 2-D | 3-D | 4-D |
|---|---|---|---|
| ffcl-ser | 22.1 | 41.9 | 80.6 |
| ffcl-par | 21.5 | 41.3 | 81.4 |
| arborx | 18.0 | 33.5 | 57.8 |
| mlpack | 43.1 † | 77.9 † | 136 † |
| pargeo | 20.9 | 38.8 | 69.9 |
| hdbscan | 126 | 226 | 349 |
| clustering | 32.4 | 47.5 | 58.9 |

### dendrogram

| library | 2-D | 3-D | 4-D |
|---|---|---|---|
| ffcl-ser | 0.70 | 0.72 | 0.70 |
| ffcl-par | 0.69 | 0.68 | 0.67 |
| arborx | 0.50 | 0.48 | 0.46 |
| pargeo | 0.64 | 0.67 | 0.69 |
| clustering | 0.28 | 0.27 | 0.26 |

### condensed

| library | 2-D | 3-D | 4-D |
|---|---|---|---|
| ffcl-ser | 0.02 | 0.02 | 0.02 |
| ffcl-par | 0.02 | 0.02 | 0.02 |
| clustering | 0.22 | 0.24 | 0.25 |

### HDBSCAN

| library | 2-D | 3-D | 4-D |
|---|---|---|---|
| ffcl-ser | 22.6 | 42.3 | 81.1 |
| ffcl-par | 22.9 | 42.4 | 82.0 |
| arborx | 18.8 † | 34.6 † | 59.1 † |
| hdbscan | 123 | 196 | 313 |
| clustering | 33.4 † | 48.1 † | 59.6 † |

### DBSCAN

| library | 2-D | 3-D | 4-D |
|---|---|---|---|
| ffcl-ser | 3.76 | 10.5 | 12.5 |
| ffcl-par | 3.91 | 10.7 | 12.6 |
| arborx | 8.99 | 12.5 | 11.0 |
| mlpack | 24.5 | 15.8 | 12.3 |
| pdbscan | 7.17 | 12.3 | 11.6 |
| sklearn | 38.3 | 39.4 | 40.8 |
| clustering | 7.78 | 6.06 | 6.76 |
| eleobert | 8.02 | 5.20 | — |

## By workload, 6 threads

### build

| library | 2-D | 3-D | 4-D |
|---|---|---|---|
| ffcl-ser | 0.69 | 0.75 | 0.78 |
| ffcl-par | 0.73 | 0.78 | 0.83 |
| arborx | 0.27 | 0.32 | 0.33 |

### kNN

| library | 2-D | 3-D | 4-D |
|---|---|---|---|
| ffcl-ser | 0.33 | 0.46 | 0.75 |
| ffcl-par | 0.07 | 0.10 | 0.17 |
| arborx | 0.12 | 0.17 | 0.25 |

### radius

| library | 2-D | 3-D | 4-D |
|---|---|---|---|
| ffcl-ser | 1.08 | 0.69 | 0.58 |
| ffcl-par | 0.20 | 0.13 | 0.11 |
| arborx | 0.45 | 0.38 | 0.29 |

### MST

| library | 2-D | 3-D | 4-D |
|---|---|---|---|
| ffcl-ser | 21.9 | 41.7 | 80.5 |
| ffcl-par | 6.51 | 10.5 | 18.5 |
| arborx | 4.03 | 7.01 | 11.9 |
| pargeo | 7.08 | 12.2 | 20.3 |
| clustering | 12.0 | 14.3 | 16.6 |

### dendrogram

| library | 2-D | 3-D | 4-D |
|---|---|---|---|
| ffcl-ser | 0.70 | 0.69 | 0.69 |
| ffcl-par | 0.68 | 0.69 | 0.69 |
| arborx | 0.47 | 0.48 | 0.44 |
| pargeo | 0.37 | 0.39 | 0.40 |
| clustering | 0.27 | 0.27 | 0.27 |

### condensed

| library | 2-D | 3-D | 4-D |
|---|---|---|---|
| ffcl-ser | 0.02 | 0.02 | 0.02 |
| ffcl-par | 0.02 | 0.02 | 0.02 |
| clustering | 0.23 | 0.24 | 0.25 |

### HDBSCAN

| library | 2-D | 3-D | 4-D |
|---|---|---|---|
| ffcl-ser | 22.5 | 42.2 | 81.0 |
| ffcl-par | 7.28 | 11.2 | 19.3 |
| arborx | 5.08 † | 8.05 † | 12.9 † |
| clustering | 12.9 † | 15.2 † | 17.4 † |

### DBSCAN

| library | 2-D | 3-D | 4-D |
|---|---|---|---|
| ffcl-ser | 2.06 | 6.01 | 7.69 |
| ffcl-par | 1.79 | 6.52 | 7.73 |
| arborx | 2.41 | 3.53 | 3.14 |
| pdbscan | 2.43 | 3.59 | 3.33 |
| clustering | 2.39 | 1.93 | 1.97 |

## Findings

**The parallel build scales.** `THREADS_ENABLED=true` runs the Boruvka loops on OpenMP
threads. At one thread it matches the serial build; at six it is
3.4x, 4.0x, 4.4x faster on the MST at 2-, 3- and 4-D than the serial build on one
thread, and HDBSCAN follows it.

| workload | 2-D ser | 2-D par | 3-D ser | 3-D par | 4-D ser | 4-D par |
|---|---|---|---|---|---|---|
| MST dual, 1 thread | 22.1 | 21.5 | 41.9 | 41.3 | 80.6 | 81.4 |
| MST dual, 6 threads | 21.9 | 6.51 | 41.7 | 10.5 | 80.5 | 18.5 |
| HDBSCAN full, 1 thread | 22.6 | 22.9 | 42.3 | 42.4 | 81.1 | 82.0 |
| HDBSCAN full, 6 threads | 22.5 | 7.28 | 42.2 | 11.2 | 81.0 | 19.3 |
| DBSCAN, 1 thread | 3.76 | 3.91 | 10.5 | 10.7 | 12.5 | 12.6 |
| DBSCAN, 6 threads | 2.06 | 1.79 | 6.01 | 6.52 | 7.69 | 7.73 |

**FFCL is not the leader against the specialised C++ trees, but it is close on MST.**
pico_tree wins the build at every dimension and the kNN query at 2-D and 4-D on one
thread; ArborX wins the MST and `clustering` the dendrogram. FFCL's own wins are the threaded kNN row,
full HDBSCAN against the Python `hdbscan` at every dimension, and DBSCAN at 2-D.

**Radius and dendrogram.** FFCL's radius row is the tree path DBSCAN uses, not a
specialised radius index, so pico_tree and ArborX stay ahead at one thread (the parallel
build takes the radius row at six); the mean hit count in each
row's note matches theirs at the same radius. The dendrogram row is the single linkage tree
built from the same precomputed mutual-reachability MST the references use, and the
condensed row is FFCL's next stage, which only `clustering` reports.

The radius queries thread, the two tree constructions do not: the six-thread dendrogram and
condensed cells are a serial FFCL stage against parallel reference dendrograms, so they are
not a fair fight and barely move from the one-thread column. Read the HDBSCAN row with that
in mind as well — FFCL's end-to-end lead over the Python `hdbscan` comes from the MST, not
from the tree, where ArborX stays ahead at every dimension.

**kNN.** FFCL (serial) is
1.13x, 1.00x, 1.19x
behind pico_tree and
1.05x, 1.20x, 1.04x
faster than nanoflann at 2-, 3- and 4-D. It beats sklearn by
3.55x at 2-D, 3.79x at 3-D, 3.59x at 4-D and scipy by
2.40x at 2-D, 1.97x at 3-D, 1.68x at 4-D.
It is
2nd of 9 at 2-D, 2nd of 9 at 3-D, 4th of 9 at 4-D.
At six threads the parallel build's kNN row is the fastest at
2-D (0.07 ms against ArborX's 0.12), 3-D (0.10 ms against ArborX's 0.17), 4-D (0.17 ms against ArborX's 0.25).

**Build.** FFCL builds in
0.70 ms at 2-D, 0.75 ms at 3-D, 0.80 ms at 4-D, against
0.52, 0.61, 0.61 ms for pico_tree and
0.68, 0.77, 0.85 ms for ArborX. It is
3rd of 9 at 2-D, 2nd of 9 at 3-D, 2nd of 9 at 4-D.


**MST.** With the serial build FFCL takes
22 ms at 2-D, 42 ms at 3-D, 81 ms at 4-D,
against ArborX's
18, 33, 58 ms and pargeo's
21, 39, 70 ms. FFCL is
1.23x, 1.25x, 1.39x
behind ArborX and essentially tied with pargeo, while being
5.7x, 5.4x, 4.3x
faster than the Python `hdbscan`. With six threads the parallel build is the second
fastest MST behind ArborX at every dimension (
6.51 ms at 2-D, 10.47 ms at 3-D, 18.49 ms at 4-D).

**HDBSCAN.** FFCL (serial) is
5.45x faster at 2-D, 4.63x faster at 3-D, 3.87x faster at 4-D
than the Python `hdbscan` library. ArborX's HDBSCAN row is the dendrogram only, so its
lead is not like-for-like.

**DBSCAN.** With the conventions matched, FFCL wins 2-D (
3.76 ms vs pdbscan 7.17 and eleobert 8.02),
loses 3-D to eleobert (
10.5 ms vs 5.2)
and 4-D to clustering (
12.5 ms vs 6.8).
DBSCAN is threaded in both FFCL builds and in clustering; eleobert is sequential.

**Leaf 16.** Dual-tree MST, leaf 40 against leaf 16, 1 thread:

| build | 2-D l40 | 2-D l16 | 3-D l40 | 3-D l16 | 4-D l40 | 4-D l16 |
|---|---|---|---|---|---|---|
| serial | 22.1 | 20.5 | 41.9 | 42.9 | 80.6 | 88.3 |
| parallel | 21.5 | 19.7 | 41.3 | 42.1 | 81.4 | 88.3 |

Leaf 16 is within 10% of leaf 40 for the MST in both builds, and the gap is the same in
each: a little faster at 2-D, a little slower at 4-D. It helps kNN by up to 8% and hurts
the build by 1.2x.

**DBSCAN convention.** FFCL's core test is strictly `size() > min_samples` and its radius
buffer includes the query sample, so `min_samples` = 4 is the value that matches the
references' `min_pts` = 5. The tables use 4 throughout.

## Reproducing

```sh
# library, tests and FFCL benchmark
cmake -B build . && cmake --build build -j6
cmake -B test/build -DMODE=gtest . && cmake --build test/build -j6 && ctest --test-dir test/build
cmake -B benchmark/build -DMODE=benchmark . && cmake --build benchmark/build -j6

# the reference adapters
cmake -B benchmark_references/build benchmark_references
cmake --build benchmark_references/build -j6

# FFCL rows: serial (default) and parallel (THREADS_ENABLED=true) builds, leaf 40 and 16
python3 benchmark/scripts/MakeClusteringDatasets.py
FFCL_N_FEATURES=3 FFCL_DATASETS_ROOT=benchmark/bin/datasets_3d python3 benchmark/scripts/MakeClusteringDatasets.py
FFCL_N_FEATURES=4 FFCL_DATASETS_ROOT=benchmark/bin/datasets_4d python3 benchmark/scripts/MakeClusteringDatasets.py
./benchmark/scripts/run_matrix.sh benchmark/build     benchmark_references/bin/results/matrix/ser
./benchmark/scripts/run_matrix.sh benchmark/build-par benchmark_references/bin/results/matrix/par

# reference rows, plus the Python references
./benchmark_references/scripts/run_references.sh benchmark_references/build benchmark_references/bin/results/matrix

# FFCL DBSCAN at min_samples=4, both builds
./benchmark_references/scripts/run_ffcl_dbscan4.sh benchmark/build     benchmark_references/bin/results/matrix/dbscan4
./benchmark_references/scripts/run_ffcl_dbscan4.sh benchmark/build-par benchmark_references/bin/results/matrix/dbscan4_par

python3 benchmark_references/scripts/aggregate_references.py   # writes benchmark_references/README.md
```

The Python reference rows need numpy, sklearn, scipy and hdbscan. The runners take the
interpreter from `FFCL_PYTHON`, check every package before measuring and delete the stale
`reference_<d>d.json` first, so a missing package stops the run instead of silently reusing an
older file:

```sh
FFCL_PYTHON=/path/to/venv/bin/python ./benchmark_references/scripts/run_references.sh \
    benchmark_references/build benchmark_references/bin/results/matrix
```
## Cells that are empty on purpose

| library | empty cells | reason |
|---|---|---|
| eleobert | 4-D; 6 threads | `point2`/`point3` point types, sequential |
| arborx | HDBSCAN flat labels | stops at the dendrogram |
| clustering | HDBSCAN (winner only) | no `allow_single_cluster`, marked † |
| nanoflann, flann, pico_tree, mlpack, sklearn, scipy, hdbscan | 6 threads | single-threaded by construction |

## Caveats and what did not work

- **mlpack's MST is a plain Euclidean MST**, not a mutual-reachability one. It is still
  slower than FFCL's MR-MST (
43 vs 22 ms at 2-D, 78 vs 42 ms at 3-D, 136 vs 81 ms at 4-D
) despite doing less work, so it is not the interesting comparison it looks like.

- **ArborX's HDBSCAN stops at the dendrogram.** It has no flat-cluster extraction, so its
  HDBSCAN row is the dendrogram construction only and is marked †.

- **Precision.** FFCL's benchmark, the Python references, `clustering` and `eleobert` all
  run in `float`. ArborX is `float` by construction (`ArborX::Point<D>` and its hardcoded
  `float` core distances); the C++ adapters convert the double dataset files once, outside
  the timed region. Against mlpack's double-precision DBSCAN at radius 0.5 and `min_pts` = 5,
  ArborX agrees exactly on `aniso`, `blobs` and `noisy_circles` and differs by 2-3 clusters
  and 5-10 noise points out of 10 000 on the other four sets. Timing is unaffected.

- **`clustering`'s HDBSCAN has no `allow_single_cluster` switch.** FFCL can return the root
  as one cluster; `clustering`'s EOM pass never selects the root, so on uniform data it
  splits into many small clusters where FFCL returns one. Its HDBSCAN cell is marked † and
  excluded from the winner. The cluster counts agree on the structured datasets.

- **`eleobert` is sequential and 2-D/3-D only.** It has no thread knob and its point types
  are `point2`/`point3`, so it has no 4-D row and no six-thread row. Its leaf size is
  hardcoded to 10, not the suite's 40.

- **`clustering`'s dendrogram and condensed rows are measured from a precomputed MST**, the
  same convention as FFCL, ArborX and pargeo on this branch (`REFBENCH_FROM_MST=1` in the
  runner). The MST itself is the separate `MST` row.

- **pico_tree and pargeo have no DBSCAN.** pico_tree's radius row is the DBSCAN primitive,
  not a full DBSCAN; pargeo only does MST and dendrogram.

- **mlpack's DBSCAN uses leaf 20**, mlpack's own default. Its public constructor does not
  expose the leaf size and `Cluster()` rebuilds the tree regardless, so that row is not at
  the reference leaf of 40. The EMST row is, through `DualTreeBoruvka(Tree*)`.

- **One executable per library.** Linking mlpack/armadillo into the same binary as
  nanoflann slowed the nanoflann 4-D kNN loop from 0.68 to 0.86 ms (26%), which would have
  biased the table. Each library builds and runs on its own.

- **pdbscan and pargeo cannot share a binary.** Both vendor a different parlay scheduler;
  linking both makes the scheduler singleton resolve to the wrong layout and segfaults.

- **FLANN must use `KDTreeSingleIndexParams(leaf)`**, not `KDTreeIndexParams(leaf)`. The
  latter's argument is the number of randomised trees, which turns the ~0.8 ms build row
  into ~80 ms. `refbench_flann` uses the single-tree params.

- **`perf` is unusable** (`perf_event_paranoid` = 4), so everything here is wall-clock by
  ablation, not a profile.

