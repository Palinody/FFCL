# FFCL on g++ 16 — rewrite, extent configurations, scaling matrix, and the 10-D kNN profile

Branch `research/10d-knn-profile`, cut from `92670fd`. Everything below was measured on this machine
(Intel i5-9600KF, 6 physical cores, no SMT, `performance` governor) unless a section says otherwise.
The report is meant to be read alongside `git diff main..HEAD`; the code this branch adds on top of
that diff is two commits, `4fea88b` (the search fix of §8) and `d388533` (two `.gitignore` lines).

---

## 1. What this branch is

`ffcl-gcc16` is FFCL rewritten so that it builds and runs well under **g++ 16**. It is a separate
lineage from `main`, which stays on **C++17** for older compilers: `main`'s `CMakeLists.txt` still
passes `-std=c++17`, and `main`'s `KDTree` is still the iterator-based one. Nothing here is a
mechanical port — the interfaces changed:

| area | `main` (C++17) | this branch (C++23) |
| --- | --- | --- |
| sample storage | iterator pairs (`std::vector<float>::iterator`) | `std::mdspan` rank-2 views (`SamplesView<T, NSamples, NFeatures>`) |
| index storage | iterator ranges | `std::span<std::size_t>` |
| bounds | `AABB`, `AABBWithCentroid`, `AABBSegmentsView`, `StaticBound`, `UnboundedBall` | `Box` / `BoxView` of `Segment`s, `Ball` / `UnboundedBall` behind one `query_bound` concept |
| tree node | `KDNodeView` over separate arrays | one `KDNode` array with span boxes and raw child pointers |
| template constraints | unconstrained, or `static_assert` inside the body | a concept on **every** template parameter (`samples_view`, `tree_samples_view`, `indices_span`, `mutable_indices_span`, `feature_value`, `sample_index`, `query_bound`, `search_buffer`, …) |
| `common/Utils.hpp` | one file | split into `math/Arithmetic.hpp`, `math/Comparison.hpp`, `math/Infinity.hpp` |
| new | — | range images (`RangeImage`, `SensorGeometry`, `PixelStencil`, `PixelNeighbourhood`) and Bogoslavskyi–Stachniss range segmentation |
| standard library | — | `std::mdspan` from libstdc++ when present, a local subset in `namespace std` when not (`common/Mdspan.hpp`) |

The extent of a samples view is a build option with three settings, described in §3.

The rewrite is 26 commits over `main`, 149 files, +8 983 / −10 514 lines.

---

## 2. What was removed as superseded

| removed | replaced by |
| --- | --- |
| `common/IteratorRange.hpp` | `std::span` / `std::mdspan` |
| `common/Utils.hpp` | `common/math/{Arithmetic,Comparison,Infinity}.hpp` plus `common/Views.hpp` |
| `datastruct/vector/SmallVector.hpp` | `std::vector` / `std::array` at the call sites |
| `datastruct/vector/FeaturesVector.hpp` | the samples view itself |
| `datastruct/vector/FeaturesMask.hpp` | the axis-selection policy takes the view directly |
| `datastruct/Interval.hpp` | `bounds::Segment` |
| `datastruct/bounds/AABB.hpp`, `AABBSegmentsView.hpp`, `AABBWithCentroid.hpp`, `BoxDistances.hpp`, `StaticBound.hpp`, `StaticBoundWithCentroid.hpp`, `UnboundedBall.hpp`, `bounds/distances/MinDistance.hpp`, `bounds/segment/{LowerBoundAndLength,LowerBoundAndUpperBound,StaticSegment}.hpp`, `bounds/segment/distances/MinDistance.hpp` | `bounds/Box.hpp`, `bounds/Segment.hpp`, `bounds/Ball.hpp` |
| `datastruct/tree/kdtree/KDNodeView.hpp` | `datastruct/tree/kdtree/KDNode.hpp` |

Six test targets went with them: `IteratorRangeTest`, `UtilsTest`, `IntervalTest`, `FeaturesMaskTest`,
`FeaturesVectorTest`, `SmallVectorTest`. Fifteen new ones came in (`ConstraintsTest`, `MdspanTest`,
`ViewsTest`, `ParallelTest`, `TimerTest`, `ArithmeticTest`, `ComparisonTest`, `InfinityTest`,
`BoxTest`, `RestartDriverTest`, `PixelNeighbourhoodTest`, `PixelStencilTest`, `RangeImageTest`,
`SensorGeometryTest`, `RangeSegmentationTest`); the suite is 52 targets and all 52 pass.

---

## 3. The three extent configurations

`FFCL_BENCH_EXTENTS` selects how much of the samples view's shape is a compile-time constant:

| value | view | what is static |
| --- | --- | --- |
| 0 `dynamic` | `SamplesView<float>` | nothing |
| 1 `static_features` | `SamplesView<float, dynamic_extent, N>` | the feature count |
| 2 `static` | `SamplesView<float, 10000, N>` | the feature count and the sample count |

Measured by the datastruct agent: single thread, 10 000 samples, **sum over 7 datasets × 3 dimensions**
(2, 3, 4 features), milliseconds.

| workload | baseline (C++17) | dynamic | static features | fully static |
| --- | --- | --- | --- | --- |
| build | 13.0 | 14.4 | 12.8 | 12.9 |
| kNN | 10.9 | 11.1 | 10.4 | 10.5 |
| DBSCAN | 97.5 | 103.4 | 97.4 | 96.9 |
| MST single | 3 229 | 2 893 | 2 315 | 2 208 |
| MST dual | 925 | 872 | 807 | 766 |
| HDBSCAN | 912 | 910 | 805 | 764 |

Against the C++17 baseline, static features is faster on every row: build −1.5%, kNN −4.6%, DBSCAN
−0.1%, MST single −28.3%, MST dual −12.8%, HDBSCAN −11.7%. Fully static reaches −31.6% on the
single-tree MST and −16.2% on HDBSCAN, but it only works at exactly 10 000 samples.

Against static features, dynamic extents cost 6 to 25%: build +12.5%, kNN +6.7%, DBSCAN +6.2%, MST
single +25.0%, MST dual +8.1%, HDBSCAN +13.0%. That is the price of the run-time feature count reaching
every distance; §8 shows where it comes from and what was done about it.

The reference report's **mixed-extent trap did not reproduce**. That report warned that static features
with run-time samples makes the tree build 60% slower. Here static features is *faster* on the build
(12.8 vs 14.4 ms, −11%). There is no mixed-extent penalty to design around.

---

## 4. g++ 11.4 against g++ 16

Measured by the fix-gcc16 agent, same sources, same flags.

| workload | g++ 16 against g++ 11.4 |
| --- | --- |
| tree build | **−17 to −20%** (clear win) |
| kNN | level |
| DBSCAN | level |
| MST single tree | level |
| MST dual tree | **+3 to +7%** (slower) |
| HDBSCAN | **+3 to +7%** (slower) |
| KMeans | +0 to +9% (slower) |
| KMedoids | +5 to +12% (slower) |

The one unambiguous compiler win is the tree build. The dual-tree paths are consistently a few
percent slower under 16, and the two iterative refinement loops (KMeans, KMedoids) lose more. None of
that is a correctness problem; it is code generation, and it is the reason the branch carries its own
perf work rather than assuming the new compiler is free.

---

## 5. The scaling matrix

5 dimensions × 3 sample counts × 2 thread counts × 3 k, seven datasets per cell, one JSON file per
(dimension, n, threads, workload, k) in `benchmark/bin/results/scaling/` (gitignored). 275 files; the five
missing ones are all 10-D / 200 000-sample MST (§6). Every number below is the **mean over the seven
datasets of the per-dataset mean**, in ms.

The matrix was measured on branch `bench/gcc16-scaling`, which is the **C++17 `main` lineage built with
g++-16** (`-std=c++17`), not on this C++23 branch. It is therefore a description of the library before
the rewrite; §8 re-measures the rewritten code at 10-D.

### kNN, 1 000 queries

| features | n | 1 thread | 6 threads | speedup |
| --- | --- | --- | --- | --- |
| 1 | 10000 | 0.29 | 0.07 | 4.3× |
| 1 | 50000 | 0.37 | 0.10 | 3.8× |
| 1 | 200000 | 0.53 | 0.13 | 4.1× |
| 2 | 10000 | 0.33 | 0.08 | 4.2× |
| 2 | 50000 | 0.48 | 0.12 | 4.1× |
| 2 | 200000 | 0.67 | 0.16 | 4.2× |
| 3 | 10000 | 0.47 | 0.10 | 4.6× |
| 3 | 50000 | 0.72 | 0.16 | 4.4× |
| 3 | 200000 | 1.05 | 0.23 | 4.6× |
| 4 | 10000 | 0.77 | 0.15 | 5.0× |
| 4 | 50000 | 1.23 | 0.25 | 4.8× |
| 4 | 200000 | 1.83 | 0.37 | 4.9× |
| 10 | 10000 | 25.9 | 4.72 | 5.5× |
| 10 | 50000 | 70.3 | 12.8 | 5.5× |
| 10 | 200000 | 240 | 45.2 | 5.3× |

### Tree build

| features | n | 1 thread | 6 threads | speedup |
| --- | --- | --- | --- | --- |
| 1 | 10000 | 0.56 | 0.55 | 1.0× |
| 1 | 50000 | 2.85 | 2.87 | 1.0× |
| 1 | 200000 | 13.5 | 13.5 | 1.0× |
| 2 | 10000 | 0.59 | 0.61 | 1.0× |
| 2 | 50000 | 3.27 | 3.31 | 1.0× |
| 2 | 200000 | 15.4 | 15.5 | 1.0× |
| 3 | 10000 | 0.62 | 0.65 | 1.0× |
| 3 | 50000 | 3.54 | 3.57 | 1.0× |
| 3 | 200000 | 16.6 | 16.6 | 1.0× |
| 4 | 10000 | 0.65 | 0.68 | 1.0× |
| 4 | 50000 | 3.74 | 3.77 | 1.0× |
| 4 | 200000 | 17.5 | 17.6 | 1.0× |
| 10 | 10000 | 0.83 | 0.83 | 1.0× |
| 10 | 50000 | 5.33 | 4.78 | 1.1× |
| 10 | 200000 | 24.5 | 24.4 | 1.0× |

### DBSCAN

| features | n | 1 thread | 6 threads | speedup |
| --- | --- | --- | --- | --- |
| 1 | 10000 | 0.34 | 0.43 | 0.8× |
| 1 | 50000 | 1.94 | 2.10 | 0.9× |
| 1 | 200000 | 9.51 | 10.5 | 0.9× |
| 2 | 10000 | 1.89 | 0.98 | 1.9× |
| 2 | 50000 | 5.35 | 2.81 | 1.9× |
| 2 | 200000 | 25.3 | 10.0 | 2.5× |
| 3 | 10000 | 5.16 | 3.07 | 1.7× |
| 3 | 50000 | 35.5 | 20.7 | 1.7× |
| 3 | 200000 | 171 | 87.9 | 1.9× |
| 4 | 10000 | 6.78 | 2.73 | 2.5× |
| 4 | 50000 | 67.2 | 21.6 | 3.1× |
| 4 | 200000 | 544 | 150 | 3.6× |
| 10 | 10000 | 11.8 | 4.22 | 2.8× |
| 10 | 50000 | 128 | 39.6 | 3.2× |
| 10 | 200000 | 1 493 | 331 | 4.5× |

### KMeans

| features | n | 1 thread | 6 threads | speedup |
| --- | --- | --- | --- | --- |
| 1 | 10000 | 3.38 | 0.90 | 3.7× |
| 1 | 50000 | 11.5 | 2.69 | 4.3× |
| 1 | 200000 | 71.8 | 14.8 | 4.9× |
| 2 | 10000 | 2.68 | 0.67 | 4.0× |
| 2 | 50000 | 17.9 | 3.86 | 4.6× |
| 2 | 200000 | 78.0 | 15.8 | 4.9× |
| 3 | 10000 | 4.15 | 0.99 | 4.2× |
| 3 | 50000 | 22.0 | 4.56 | 4.8× |
| 3 | 200000 | 95.7 | 19.1 | 5.0× |
| 4 | 10000 | 4.99 | 1.16 | 4.3× |
| 4 | 50000 | 26.0 | 5.40 | 4.8× |
| 4 | 200000 | 103 | 20.3 | 5.1× |
| 10 | 10000 | 12.9 | 2.82 | 4.6× |
| 10 | 50000 | 71.2 | 14.1 | 5.1× |
| 10 | 200000 | 328 | 62.7 | 5.2× |

### KMedoids, 10 000 samples only

KMedoids keeps a full n × n distance matrix, so 50 000 samples would need 10 GB and 200 000 would need
160 GB. Only the 10 000-sample cells were measured, with fixed starting medoids and a five-swap-pass
cap.

| features | n | 1 thread | 6 threads | speedup |
| --- | --- | --- | --- | --- |
| 1 | 10000 | 1 099 | 353 | 3.1× |
| 2 | 10000 | 872 | 298 | 2.9× |
| 3 | 10000 | 678 | 255 | 2.7× |
| 4 | 10000 | 850 | 286 | 3.0× |
| 10 | 10000 | 880 | 271 | 3.3× |

### MST, single tree

Reduced to the cells that were measured: 2, 3 and 10 features at 10 000 and 50 000 samples, k = 2.
The 200 000-sample single-tree rows are in §6 because they are the interesting ones.

| features | n | 1 thread | 6 threads | speedup |
| --- | --- | --- | --- | --- |
| 2 | 10000 | 68.5 | 64.3 | 1.1× |
| 2 | 50000 | 1 157 | 1 103 | 1.0× |
| 3 | 10000 | 127 | 118 | 1.1× |
| 3 | 50000 | 2 834 | 2 736 | 1.0× |
| 10 | 10000 | 2 000 | 1 674 | 1.2× |
| 10 | 50000 | 48.2 s | 27.8 s | 1.7× |

### MST, dual tree

| features | n | k=2 1t | k=2 6t | 2 speedup | k=5 1t | k=5 6t | 5 speedup | k=10 1t | k=10 6t | 10 speedup |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 10000 | 8.81 | 3.64 | 2.4× | 9.67 | 3.77 | 2.6× | 9.12 | 3.49 | 2.6× |
| 1 | 50000 | 71.5 | 25.8 | 2.8× | 79.3 | 29.3 | 2.7× | 75.4 | 27.7 | 2.7× |
| 1 | 200000 | 769 | 210 | 3.7× | 854 | 243 | 3.5× | 854 | 225 | 3.8× |
| 2 | 10000 | 16.3 | 5.14 | 3.2× | 17.1 | 5.15 | 3.3× | 15.5 | 4.67 | 3.3× |
| 2 | 50000 | 123 | 35.4 | 3.5× | 127 | 38.2 | 3.3× | 113 | 34.7 | 3.2× |
| 2 | 200000 | 1 374 | 264 | 5.2× | 1 185 | 290 | 4.1× | 1 302 | 255 | 5.1× |
| 3 | 10000 | 30.8 | 7.86 | 3.9× | 30.3 | 7.69 | 3.9× | 26.8 | 6.89 | 3.9× |
| 3 | 50000 | 232 | 59.5 | 3.9× | 205 | 57.5 | 3.6× | 191 | 52.2 | 3.7× |
| 3 | 200000 | 2 138 | 380 | 5.6× | 2 158 | 366 | 5.9× | 1 453 | 321 | 4.5× |
| 4 | 10000 | 63.2 | 13.9 | 4.5× | 59.2 | 13.3 | 4.4× | 55.1 | 11.7 | 4.7× |
| 4 | 50000 | 456 | 106 | 4.3× | 403 | 95.6 | 4.2× | 362 | 84.9 | 4.3× |
| 4 | 200000 | 3 385 | 671 | 5.0× | 3 038 | 601 | 5.1× | 2 445 | 547 | 4.5× |
| 10 | 10000 | 906 | 179 | 5.1× | 834 | 164 | 5.1× | 734 | 143 | 5.1× |
| 10 | 50000 | 11.6 s | 2 203 | 5.3× | 13.2 s | 2 096 | 6.3× | 14.0 s | 2 055 | 6.8× |
| 10 | 200000 | — | — | — | — | — | — | — | — | — |

### HDBSCAN, full pipeline

| features | n | k=2 1t | k=2 6t | 2 speedup | k=5 1t | k=5 6t | 5 speedup | k=10 1t | k=10 6t | 10 speedup |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 10000 | 9.46 | 4.56 | 2.1× | 10.5 | 4.76 | 2.2× | 9.93 | 4.22 | 2.4× |
| 1 | 50000 | 76.6 | 34.1 | 2.2× | 83.4 | 37.9 | 2.2× | 81.1 | 36.8 | 2.2× |
| 1 | 200000 | 849 | 247 | 3.4× | 945 | 276 | 3.4× | 844 | 258 | 3.3× |
| 2 | 10000 | 17.1 | 5.86 | 2.9× | 17.7 | 5.92 | 3.0× | 16.3 | 5.51 | 3.0× |
| 2 | 50000 | 130 | 40.7 | 3.2× | 128 | 43.2 | 3.0× | 116 | 39.4 | 2.9× |
| 2 | 200000 | 1 333 | 304 | 4.4× | 1 327 | 325 | 4.1× | 1 263 | 296 | 4.3× |
| 3 | 10000 | 31.7 | 8.72 | 3.6× | 30.6 | 8.42 | 3.6× | 28.1 | 7.57 | 3.7× |
| 3 | 50000 | 240 | 65.9 | 3.6× | 211 | 63.5 | 3.3× | 193 | 58.0 | 3.3× |
| 3 | 200000 | 2 607 | 425 | 6.1× | 1 927 | 405 | 4.8× | 1 512 | 364 | 4.2× |
| 4 | 10000 | 63.8 | 14.7 | 4.3× | 59.3 | 14.2 | 4.2× | 53.8 | 12.5 | 4.3× |
| 4 | 50000 | 463 | 114 | 4.1× | 402 | 103 | 3.9× | 385 | 90.9 | 4.2× |
| 4 | 200000 | 3 408 | 714 | 4.8× | 4 169 | 639 | 6.5× | 2 172 | 564 | 3.8× |
| 10 | 10000 | 899 | 179 | 5.0× | 863 | 165 | 5.2× | 785 | 143 | 5.5× |
| 10 | 50000 | 13.5 s | 2 207 | 6.1× | 15.5 s | 2 100 | 7.4× | 11.5 s | 2 059 | 5.6× |
| 10 | 200000 | 195.9 s | 20.8 s | 9.4× | 245.8 s | 22.4 s | 11.0× | 124.3 s | 24.5 s | 5.1× |

---

## 6. Where scaling breaks down

**Single-tree MST at 10-D / 200 000 does not finish.** The cell was killed by the 5 400 s (90 min)
timeout and the result file records it: `{"algorithm": "mst", "stage": "failed", "note": "timeout after
5400s"}`. The dual-tree cells for the same (10, 200 000) point were never reached. The single-tree row
is the only workload in the matrix that has to be extrapolated rather than read.

Single-tree MST against n, one thread, k = 2:

| features | 10 000 | 50 000 | 200 000 | 10k → 200k |
| --- | --- | --- | --- | --- |
| 1 | 70.7 | 2 014 | 201.3 s | 2 847× |
| 2 | 68.5 | 1 157 | 59.1 s | 863× |
| 3 | 127 | 2 834 | 200.1 s | 1 576× |
| 4 | 200 | 4 337 | 262.6 s | 1 313× |
| 10 | 2 000 | 48.2 s | > 1 h | > 1 800× |

n grows 20× and the cost grows 800 to 2 800×. That is far worse than n log n; the single-tree Boruvka
step is a kNN-shaped query per sample per round, and at 10 features the queries stop pruning (§8).

**The 4 → 10 feature step is the cliff.** kNN, one thread:

| n | 4 features | 10 features | ratio |
| --- | --- | --- | --- |
| 10 000 | 0.77 | 25.9 | **33.5×** |
| 50 000 | 1.23 | 70.3 | **57.0×** |
| 200 000 | 1.83 | 240 | **131.7×** |

The 1 → 2 → 3 → 4 steps are 1.1×, 1.4×, 1.6×. The 4 → 10 step is 33×, and it gets worse with n
because the tree's advantage over a scan shrinks as the dimension rises. Everything downstream
inherits it: core distances are kNN queries, so the MST and HDBSCAN rows inherit it too.

**DBSCAN loses its grid path above 3 features.** `kMaxGridFeatures` is 3: up to 3 features DBSCAN runs
on a sparse grid with a fixed stencil and no distance calls per sample; from 4 features it falls back to
radius queries on the tree. At 200 000 samples, one thread:

| features | 1 | 2 | 3 | 4 | 10 |
| --- | --- | --- | --- | --- | --- |
| DBSCAN, ms | 9.5 | 25.3 | 171 | **544** | 1 493 |

3 → 4 features is 3.2× for one extra column. The grid path itself degrades 18× from 1-D to 3-D
(9.5 → 171 ms) because the cell count grows with the dimension, but it is still the cheaper path at 3-D.

**k = 2 is the expensive end of the k axis, not the cheap one.** At one thread, k = 2 costs 1.05 to
1.58× the k = 10 time (HDBSCAN 10-D / 10 000: 899 vs 785 ms; 4-D / 200 000: 3 408 vs 2 172 ms). It is
the slowest of the three k in 8 of the 15 HDBSCAN cells and 6 of the 14 MST-dual cells; at 4-D /
200 000 k = 5 overtakes it. Boruvka's first step is taken from the kNN edges the core-distance queries
just kept, so a smaller k starts with more components and needs more later rounds; the per-round cost
does not fall as fast as the round count rises.

**Thread scaling, measured ranges over every complete cell** (the summary circulated earlier was kNN
5.2×, KMeans 5.0×, KMedoids 3×, DBSCAN 0.9–4.5×, MST single 2.4–3.9×, MST dual 2.8–4.8×, HDBSCAN
2.4–4.7×, tree build 1.0×; the wider ranges below come from the 200 000-sample cells that finished
after that summary):

| workload | min | median | max | note |
| --- | --- | --- | --- | --- |
| kNN | 3.8× | 4.6× | 5.5× | best at 10 features |
| KMeans | 3.8× | 4.8× | 5.2× | |
| KMedoids | 2.7× | 3.0× | 3.3× | 10 000 samples only |
| DBSCAN | 0.8× | 2.0× | 4.5× | **1-D is slower with 6 threads** |
| MST single | 1.0× | 1.2× | 5.8× | the 10k/50k cells are ~1.05×, i.e. serial |
| MST dual | 2.4× | 4.0× | 6.8× | |
| HDBSCAN | 2.1× | 3.9× | 11.0× | the 11× is a 200k cell, see §10 |
| tree build | 1.0× | 1.0× | 1.1× | **entirely serial** |

Two of those deserve a sentence each.

- **Tree build is serial.** 1.0× at every dimension and every n. The build recurses on one thread and
  nothing in `KDTree::build` is parallel. It is 0.55 to 24.5 ms across the matrix, so it is not the
  bottleneck yet, but it is the one stage that does not move at all.
- **DBSCAN at 1-D is slower with 6 threads** (0.8 to 0.9×). At 1-D the per-sample grid work is small
  enough that the parallel region costs more than it saves. From 2-D up it scales 1.7 to 4.5×.

---

## 7. 1-D correctness

The benchmark agent did not record 1-D correctness results, so they are **outstanding**: there is no
label comparison against a reference for the 1-D cells of the matrix.

What does exist is the kNN exactness check from §8, which covers 1-D: on all seven datasets at 1-D,
k = 2 and k = 10, in both the dynamic and static-features configurations, every query's neighbour set
matched a brute-force scan exactly. That covers the search path only — DBSCAN, MST, HDBSCAN and the
clustering labels at 1-D are untested.

---

## 8. The 10-D kNN profile

`perf` is unusable on this machine (`perf_event_paranoid` = 4), so the counters are instrumented into a
copy of the headers (`benchmark/bin/prof10d/`, gitignored, regenerated by `make_shadow.sh`). The driver
builds the tree with the benchmark's own options (midpoint split on the axis of maximum spread, depth
cap 64, leaf `sqrt(n)/3` = 33), runs 1 000 queries, and compares every answer against a brute-force
scan. n = 10 000, means over the seven datasets.

### The question

*Is the traversal degrading toward brute force, or is it the per-candidate cost?*

**Both, and at 10-D they are comparable in size.** Before the fix, k = 2 scanned 2 805 of the 10 000
samples per query (28%) and k = 10 scanned 4 878 (49%); on `no_structure` at k = 10 it scanned 9 868,
i.e. 98.7% — a full brute-force scan with extra steps. Each of those distances also cost 3.6 to 6.5×
what a brute-force distance costs, because the leaf scan fell through to the run-time kernel and
because the samples are reached through a tree order that is not sequential.

| | 2-D k=2 | 4-D k=2 | 10-D k=2 | 10-D k=10 |
| --- | --- | --- | --- | --- |
| distances per query | 35 | 111 | 2 805 | 4 878 |
| as a fraction of a brute-force scan | 0.35% | 1.1% | 28% | 49% |
| ns per distance, kd-tree | 12.3 | 10.9 | 12.4 | 11.9 |
| ns per distance, brute force | 1.90 | 1.93 | 3.27 | 3.27 |
| kd-tree cost per distance, relative | 6.5× | 5.6× | 3.8× | 3.6× |

So at 10-D a kd-tree distance costs 3.8× a brute-force one and there are 2 805 of them instead of
10 000: the tree is only ~1.0× faster than brute force end to end (34.7 ms against 32.7 ms on the same
data). It is not a bug that the tree degrades at 10-D; it is the expected behaviour of a kd-tree, and
the numbers above are what "expected" looks like.

### Where the traversal goes

Per query, mean over the seven datasets, dynamic extents:

| d | k | distances before | distances after | leaves before | leaves after | nodes before | nodes after | nodes visited before | after |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2 | 2 | 35 | 35 | 1.5 | 1.5 | 12.7 | 12.7 | 1.4% | 1.4% |
| 2 | 10 | 70 | 70 | 3.1 | 3.1 | 16.7 | 16.7 | 1.8% | 1.8% |
| 4 | 2 | 111 | 111 | 5.1 | 5.1 | 25.3 | 25.3 | 2.6% | 2.6% |
| 4 | 10 | 295 | 295 | 13.8 | 13.8 | 48.6 | 48.6 | 4.9% | 4.9% |
| 10 | 2 | 2 805 | **1 358** | 135.5 | **62.4** | 312.4 | **181.0** | 31.0% | **17.9%** |
| 10 | 10 | 4 878 | **2 557** | 238.5 | **119.7** | 505.4 | **307.5** | 50.4% | **30.5%** |

Candidates offered to the buffer and admitted are the same number for the plain kNN buffer (the
threshold test sits in the scan loop, before the buffer is entered): 8.7 candidates per query at
10-D k = 2, 44.5 at k = 10, against 1 358 and 2 557 distances computed. **99.4% and 98.3% of the
distance computations are thrown away.** The buffer is not the problem; the traversal is feeding it.

### Why: the sibling prune was one axis wide

The single-tree traversal decides whether to visit a sibling subtree in `KDNode::select_sibling_node`.
It compared

```
|cut_value − query[cut_axis]|  ≤  furthest_distance
```

— the gap along the parent's cut axis alone, against the whole furthest distance. That is the
box-to-point lower bound with every other axis dropped. The correct bound is the sum of the squared
gaps over all axes against the squared furthest distance, and the node boxes are tight, so the box
bound strictly dominates the axis bound (measured: the axis bound never pruned a subtree the box bound
would have visited — `axis_missed = 0` in every cell).

How badly the axis bound does, per query at 10-D:

| d | k | sibling tests | pruned by the axis bound | pruned by the box bound | pruned by the box but let through by the axis |
| --- | --- | --- | --- | --- | --- |
| 2 | 2 | 11 | 11 (95%) | 11 (96%) | 0.1 |
| 4 | 2 | 20 | 16 (80%) | 17 (85%) | 1.1 |
| 10 | 2 | 119 | 26 (22%) | 57 (48%) | **31** |
| 10 | 10 | 188 | 20 (10%) | 69 (37%) | **49** |

At 2 to 4 features the axis bound is nearly as good as the box bound. At 10 features it rejects a fifth
of the siblings where the box bound rejects half, and of the subtrees the box bound prunes the axis
bound misses **54% at k = 2 and 71% at k = 10**.

The same collapse shows in the dual-tree node-pair prune, which already used the box-to-box bound
(`EdgesBuffer::cost`, squared minimum distance between two boxes against the component's current best
candidate). It is not a code problem — it is the geometry:

| features | node-pair tests per MST | pruned by the box-to-box bound |
| --- | --- | --- |
| 2 | 71 012 | 31.4% |
| 4 | 301 805 | 28.1% |
| 10 | 1 161 108 | **8.2%** (0.0% on `no_structure`) |

Sixteen times more node pairs to score at 10-D than at 2-D, and four times fewer of them prunable.

### The second cause: the leaf scan fell off the fast path

`dispatch_n_features` turned a run-time feature count into a compile-time one for 1, 2, 3 and 4
features and fell through to `dynamic_extent` for anything else. The leaf scan's fast path
(`scan_indices_n<NFeatures>` with the query hoisted into a `std::array` and the unrolled pointer
kernel) is guarded by `NFeatures != dynamic_extent`, so **a 10-feature dataset took the generic path**:
a `std::span` construction and a second four-way dispatch per candidate, then
`std::transform_reduce`. The same traversal, same counters, same tree, static features against
dynamic:

| | dynamic | static features | ratio |
| --- | --- | --- | --- |
| 10-D k=2 | 34.7 ms | 24.2 ms | 1.44× |
| 10-D k=10 | 58.3 ms | 40.1 ms | 1.45× |
| 4-D k=2 | 1.21 ms | 1.11 ms | 1.09× |
| 2-D k=2 | 0.43 ms | 0.41 ms | 1.05× |

At 2 and 4 features the dispatch chain covers the count and there is nothing to lose; at 10 it fell off
the end.

### The fix

Two changes, one commit (`4fea88b`):

1. **`dispatch_n_features` covers 1 to 16 features** instead of 1 to 4 (`common/Views.hpp`). Ten
   features cost seven comparisons, once per leaf, instead of a span construction and a second
   dispatch per candidate. This also fixes the dual-tree base case and the core-distance queries,
   which dispatch through the same helper.
2. **The sibling prune tests the sibling's tight box**, after the plane test as a cheap pre-filter
   (`KDNode::select_sibling_node`, `StaticBuffer::can_improve`). Up to 4 features the plane test
   rejects 80 to 95% of the siblings on its own and the box loop is skipped, which is what keeps the
   2- and 4-feature paths where they were. `can_improve` is `[[gnu::noinline]]`: inlined into the
   recursive traversal its loop cost the 2-feature path 6% in register pressure alone.

### The result

10 000 samples, 1 000 queries, single thread, seven datasets, interleaved best-of-N. `base` is
`92670fd`, `disp` is change 1 only, `box` is change 2 only, `both` is the commit.

| d | k | base | disp | box | both | base / both |
| --- | --- | --- | --- | --- | --- | --- |
| 2 | 2 | 0.446 ms | 0.454 | 0.440 | 0.440 | 1.01× |
| 2 | 10 | 0.877 ms | 0.879 | 0.860 | 0.873 | 1.01× |
| 4 | 2 | 1.239 ms | 1.242 | 1.130 | 1.133 | 1.09× |
| 4 | 10 | 2.889 ms | 2.890 | 2.495 | 2.517 | 1.15× |
| 10 | 2 | 35.78 ms | 30.76 | 19.80 | **17.35** | **2.06×** |
| 10 | 10 | 59.69 ms | 51.11 | 35.22 | **30.56** | **1.95×** |

The benchmark harness agrees (k = 2, its own binary, 12 interleaved runs at 2-D and 8 at 4-D and
10-D):

| d | before | after | ratio |
| --- | --- | --- | --- |
| 2 | 0.3577 ms | 0.3580 ms | 1.00× |
| 4 | 0.822 ms | 0.823 ms | 1.00× |
| 10 | 27.19 ms | 15.59 ms | **1.74×** |

The two changes are roughly additive at 10-D (1.16× from the dispatch, 1.7 to 1.8× from the box prune)
and both are needed: the box prune alone leaves the per-distance cost high, the dispatch alone leaves
the distance count high.

Downstream, `all` workloads, one thread, 10 000 samples, three runs each, mean over seven datasets:

| workload | 2-D before → after | 4-D before → after | 10-D before → after |
| --- | --- | --- | --- |
| kNN | 0.36 → 0.36 ms | 0.83 → 0.81 ms | 27.3 → **15.5 ms (1.76×)** |
| MST single tree | 60.3 → 52.3 ms (1.15×) | 182.3 → 169.2 ms (1.08×) | 1 878 → **969 ms (1.94×)** |
| MST dual tree | 17.1 → 16.6 ms | 60.8 → 60.9 ms | 904 → **639 ms (1.42×)** |
| HDBSCAN | 18.1 → 17.6 ms | 62.1 → 61.5 ms | 906 → **640 ms (1.42×)** |
| DBSCAN | 1.72 → 1.69 ms | 8.20 → 8.15 ms | 13.0 → **10.9 ms (1.19×)** |
| KMeans | 3.05 → 3.00 ms | 5.71 → 5.94 ms | 15.7 → 15.8 ms |
| KMedoids | 937 → 905 ms | 922 → 941 ms | 919 → 925 ms |
| tree build | 0.70 → 0.69 ms | 0.77 → 0.75 ms | 0.93 → 0.93 ms |

No workload regresses. The dual-tree Boruvka and HDBSCAN rows gain 1.42×, and both rows include the
core-distance kNN pass. Split by change, the dual-tree row is 906 → 693 ms from the dispatch alone
(1.31×) and 906 → 833 ms from the box prune alone (1.09×): the gain is the **dispatch**, in the
leaf/leaf base cases and in the core-distance queries. The dual-tree traversal's own node-pair bound
was already the box bound and is unchanged. The single-tree Boruvka row gains
1.94×, and there the box prune is the larger half (1.73× on its own) because its Boruvka step is a
single-tree traversal.

Correctness: every kNN answer was checked against brute force on 1, 2, 4 and 10 features × k = 2 and
10 × seven datasets × both extent configurations — **112 cells, 0 mismatches** — and the 52-target
unit suite passes.

### What is inherent and what was fixed

| | verdict |
| --- | --- |
| leaf scan falling to the run-time kernel at 5+ features | **fixed** (dispatch to 16) |
| sibling prune one axis wide | **fixed** (box lower bound) |
| per-distance cost 3.6 to 6.5× a brute-force distance | mostly inherent: random access into the sample array, plus per-leaf and per-admission overhead. The dispatch fix removes 14% of it at 10-D (12.4 → 10.7 ns per distance, same traversal, dynamic extents); the rest is the access pattern. |
| 8.2% node-pair prune at 10-D | inherent: box lower bounds are weak in high dimension. The fix does not touch the dual tree and does not need to. |
| 26 to 31% of nodes still visited at 10-D after the fix | inherent. A kd-tree at 10-D prunes poorly; there is no remaining bug to find. |

The remaining 10-D kNN cost is 1 358 distances per query at 11 to 12 ns each (15.5 ms measured, against
27.2 ms before). A brute-force scan is 10 000 distances at 3.3 ns each, 32.7 ms, so the tree is now
1.9 to 2.1× faster than the scan — which is the honest number for a kd-tree at 10 features on 10 000
samples, and it was 1.0× before the fix.

---

## 9. Known issues left open

1. **`common::infinity<int>()` returns 0.** The foundations branch had constrained `infinity<T>` to
   arithmetic types and returned `std::numeric_limits<T>::max()` for integral ones; that fix was
   reverted when `common/` was taken from the datastruct branch at the merge. Today
   `infinity<int>()` is `std::numeric_limits<int>::infinity()`, which is 0, so an integral tree
   defaults to a single leaf and an integral buffer's "no candidate yet" marker means "at distance
   zero". The library only instantiates the clustering algorithms on floating point features, so
   nothing in the test suite catches it.
2. **The README still describes the pre-refactor types.** `README.md` lists `FeaturesVector`,
   `FeaturesMask`, `SmallVector`, `AABB`, `AABBWithCentroid`, `KDNodeView`, `Utils` and
   `UnboundedBall` in the component table and in the architecture diagram. None of those exist on this
   branch.
3. **Single-tree MST has no parallel path.** Its thread scaling is 1.0 to 1.2× at 10 000 and 50 000
   samples; only the 200 000-sample cells reach 4.5×, and those are inflated (§10). The Boruvka step
   loops over queries on one thread.
4. **Tree build is serial.** 1.0× everywhere, §6.

---

## 10. Caveats

- **The machine was shared with other agents for much of the run.** The scaling matrix ran five
  one-thread lanes concurrently with a sixth core left free, but other work (this profile, other
  branches) competed for cores. The 200 000-sample single-thread MST and HDBSCAN rows carry roughly
  **1.5× inflation**, which is why their speedup columns read 4.5 to 11× while the 10 000 and 50 000
  cells of the same workload read 1.0 to 3.9×. **Treat every 6-thread speedup on a 200 000-sample row
  as an upper bound.**
- The scaling matrix was measured on `bench/gcc16-scaling` (C++17 sources, g++-16). The §8 numbers are
  the C++23 branch. They are not the same library and should not be subtracted from each other.
- The 10-D / 200 000 MST cells are missing: single tree k = 2 timed out, k = 5 and k = 10 and all
  three dual-tree cells were never reached.
- Each cell is the mean over seven datasets of the per-dataset mean; the per-dataset spread is large
  (at 10-D / 10 000, k = 2, the kNN time runs from 7.0 ms on `aniso` to 43.3 ms on `noisy_circles`), so
  a cell mean hides a factor of six.
- KMedoids cells use fixed initial medoids and a five-pass swap cap, so they are comparable to each
  other but not to a default-parameter run.
- The §8 timings were taken while the scaling matrix was still running and are pinned to one CPU with
  best-of-N; the ratios are interleaved and reliable, the absolute milliseconds are 10 to 40% above a
  quiet machine.
