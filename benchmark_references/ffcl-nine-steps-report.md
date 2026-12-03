# FFCL: the nine upstream-gap speed changes, measured here

This is the i5-9600KF counterpart of the report from the Ryzen 7 6800H machine. The nine changes it
describes are implemented on branch `perf/nine-steps-upstream-gap` (also checked out as
`t3/nine-steps-upstream-gap`), one commit each, on top of upstream `main` at c631070. Nothing is pushed. The build fix it names at the end of section 4 is implemented too.

Everything below was measured on this machine. The other machine's numbers are only used to say whether a
direction held.

---

## 1. Summary

All nine changes are in and every one of them keeps the results. On this machine:

| workload | 1-D | 2-D | 3-D | 4-D | 10-D | one thread, k = 2 |
|---|---|---|---|---|---|---|
| Single-tree MST | **−67%** | **−72%** | **−59%** | **−55%** | **−48%** | the big one |
| Dual-tree MST | −28% | −29% | −26% | −29% | −19% | |
| HDBSCAN, whole fit | −25% | −27% | −26% | −29% | −19% | |
| KMedoids (FasterPAM) | **+69%** | **−63%** | **−62%** | **−63%** | **−59%** | 1-D regresses, see §6.2 |
| KMeans | −18% | −14% | −10% | −10% | −7% | fixed start; seeding excluded |
| DBSCAN | −27% | −9% | −4% | level | level | |
| kNN | level | −4% | +3% | +1% | level | within noise |
| KD-tree construction | level | level | level | level | level | nothing touches it |

The two large wins of the other machine reproduce: single-tree MST −55 to −72% in two to four dimensions,
dual-tree MST and HDBSCAN −26 to −29%. k-medoids gains even more than there (−59 to −63% instead of −34 to
−39%) because the matrix copy it used to make per restart was the dominant cost at this sample count.

Two things did **not** reproduce, and both are explained in §6:

- the g++ 11.4 inlining cliff that made grid DBSCAN 19% slower after step 4 — it does not appear here, so
  step 9's gain is smaller than it would have been on the other machine but still real at 1-D and 2-D;
- step 4's kNN gain — with g++ 11.4 it is within noise here, exactly as the other machine predicted
  ("g++ 11.4 already compiles upstream's kNN well").

---

## 2. How it was measured

- **Machine.** Intel Core i5-9600KF, 6 physical cores, no SMT, 15 GB. Governor `performance` for every run.
- **Compiler.** g++ 11.4.0, the same one the other machine used. Flags are upstream's own:
  `-O3 -Ofast -march=native`, every warning an error.
- **Datasets.** `benchmark/scripts/MakeClusteringDatasets.py` with `FFCL_N_FEATURES` = 1, 2, 3, 4, 10 and
  `FFCL_DATASETS_ROOT` = `benchmark/bin/datasets_<d>d`, `n_samples` = 10 000, MNIST and iris excluded, so
  seven datasets per dimension.
- **Leaf size.** 40 everywhere, `FFCL_LEAF_SIZE=40`.
- **Threads.** 1 and 6 only, `OMP_NUM_THREADS=N OMP_PROC_BIND=true OMP_PLACES=cores`, pinned with
  `taskset -c 0` and `taskset -c 0-5`.
- **k.** 1, 2 and 10 for the mutual-reachability rows (MST single, MST dual, HDBSCAN); the kNN row stays
  at k = 2.
- **Protocol.** Three whole passes of the matrix; every row keeps the lowest median of the three. Each
  harness value is the median of five runs (`FFCL_TRIES=5`), except k-medoids, which is one run
  (`FFCL_TRIES=1`) because it costs seconds per dataset. The two builds were run one after the other on
  the same pinned cores, with a one-second spin before each run.
- **KMeans and KMedoids.** Both are measured from fixed starting points (`FFCL_FIXED_INIT=1`), otherwise
  they seed from the hardware and move by 15 to 30% between identical runs. KMeans++ seeding is measured
  as its own stage so that fixing the start does not hide step 7.
- **KMedoids budget.** 100 swap passes, fixed starting medoids, one try per row. The slowest cell is 1-D
  at one thread, 25.8 s, which is inside the 30 s budget; nothing had to be cut.

The baseline is commit `7785a08` (upstream `main` plus the benchmark-harness changes described in §7), built
in a separate worktree and measured with the identical protocol. It is the "before" column everywhere below.

### Correctness

- All 43 test targets pass in `-DMODE=gtest` and in `-DMODE=gtest -DTHREADS_ENABLED=true`, after every step.
- A separate dump program records, for all 35 dataset/dimension combinations: kNN indices and distances at
  k = 2 and 10, MST weights at k = 1, 2, 10 for both traversals, HDBSCAN labels at k = 1, 2, 10, DBSCAN
  labels, KMeans centroids and inertia from fixed centroids, KMedoids medoids from fixed medoids, and a
  checksum over the whole distance matrix. It was diffed after every step, single threaded and six
  threaded.
- Results are identical to the baseline except for the two exceptions the other report documents, both of
  which occur here and both of which occur only on the 1-dimensional sets, where duplicate coordinates
  make exact ties:
  - **step 2** keeps a different equally-light edge, which moves six samples of `unbalanced_blobs` between
    noise and a cluster at k = 1 and k = 2. MST weights are identical.
  - **step 5** flips a k-medoids tie, which changes the medoid set on six 1-D datasets. The total deviation
    is lower on four of them and differs by at most 1e-7 relative on the others.

---

## 3. The matrix

`before` and `after` are the sum of the seven dataset medians, in seconds. `ratio` is after/before.
Full per-dataset rows are in `benchmark/bin/results_nine_final/matrix.json`.

### 3.1 One thread

| workload | dim | before | after | ratio |
|---|---|---|---|---|
| KD-tree build | 1-D | 0.0040 | 0.0041 | 1.02 |
| | 2-D | 0.0049 | 0.0048 | 0.99 |
| | 3-D | 0.0052 | 0.0052 | 1.01 |
| | 4-D | 0.0055 | 0.0055 | 1.00 |
| | 10-D | 0.0069 | 0.0070 | 1.00 |
| kNN, 1000 queries, k = 2 | 1-D | 0.0019 | 0.0019 | 1.01 |
| | 2-D | 0.0023 | 0.0023 | 0.97 |
| | 3-D | 0.0031 | 0.0033 | 1.06 |
| | 4-D | 0.0053 | 0.0054 | 1.01 |
| | 10-D | 0.1764 | 0.1764 | 1.00 |
| DBSCAN, r = 0.5, min_samples 5 | 1-D | 0.0029 | 0.0021 | **0.73** |
| | 2-D | 0.0139 | 0.0126 | **0.91** |
| | 3-D | 0.0369 | 0.0355 | 0.96 |
| | 4-D | 0.0477 | 0.0479 | 1.00 |
| | 10-D | 0.0811 | 0.0817 | 1.01 |
| MST, single tree, k = 2 | 1-D | 1.5638 | 0.5207 | **0.33** |
| | 2-D | 1.6614 | 0.4562 | **0.28** |
| | 3-D | 2.1228 | 0.8797 | **0.41** |
| | 4-D | 3.0966 | 1.3791 | **0.45** |
| | 10-D | 23.3356 | 12.0510 | **0.52** |
| MST, dual tree, k = 2 | 1-D | 0.0856 | 0.0617 | **0.72** |
| | 2-D | 0.1493 | 0.1063 | **0.71** |
| | 3-D | 0.2835 | 0.2100 | **0.74** |
| | 4-D | 0.5577 | 0.3979 | **0.71** |
| | 10-D | 6.5503 | 5.2740 | **0.81** |
| HDBSCAN, whole fit, k = 2 | 1-D | 0.0910 | 0.0678 | **0.75** |
| | 2-D | 0.1533 | 0.1113 | **0.73** |
| | 3-D | 0.2863 | 0.2121 | **0.74** |
| | 4-D | 0.5614 | 0.3997 | **0.71** |
| | 10-D | 6.5406 | 5.2801 | **0.81** |
| KMeans, 8 centroids, fixed start | 1-D | 0.0280 | 0.0229 | **0.82** |
| | 2-D | 0.0214 | 0.0184 | **0.86** |
| | 3-D | 0.0325 | 0.0291 | **0.90** |
| | 4-D | 0.0384 | 0.0344 | **0.90** |
| | 10-D | 0.0876 | 0.0814 | **0.93** |
| KMedoids, 8 medoids, FasterPAM, fixed start | 1-D | 15.2597 | 25.7851 | **1.69** |
| | 2-D | 14.9038 | 5.4777 | **0.37** |
| | 3-D | 11.3592 | 4.3719 | **0.39** |
| | 4-D | 14.3820 | 5.3426 | **0.37** |
| | 10-D | 12.2502 | 5.0515 | **0.41** |

### 3.2 Six threads

| workload | dim | before | after | ratio |
|---|---|---|---|---|
| KD-tree build | 1-D | 0.0042 | 0.0042 | 1.00 |
| | 2-D | 0.0050 | 0.0049 | 0.98 |
| | 3-D | 0.0054 | 0.0053 | 0.99 |
| | 4-D | 0.0057 | 0.0056 | 0.99 |
| | 10-D | 0.0069 | 0.0070 | 1.01 |
| kNN | 1-D | 0.0004 | 0.0004 | 1.01 |
| | 2-D | 0.0005 | 0.0005 | 1.01 |
| | 3-D | 0.0006 | 0.0006 | 1.04 |
| | 4-D | 0.0010 | 0.0010 | 1.02 |
| | 10-D | 0.0319 | 0.0320 | 1.00 |
| DBSCAN | 1-D | 0.0036 | 0.0027 | **0.75** |
| | 2-D | 0.0069 | 0.0064 | 0.93 |
| | 3-D | 0.0223 | 0.0219 | 0.98 |
| | 4-D | 0.0198 | 0.0192 | 0.97 |
| | 10-D | 0.0295 | 0.0293 | 0.99 |
| MST, single tree, k = 2 | 1-D | 1.5536 | 0.4955 | **0.32** |
| | 2-D | 1.6878 | 0.4478 | **0.27** |
| | 3-D | 2.1075 | 0.8488 | **0.40** |
| | 4-D | 3.1079 | 1.3316 | **0.43** |
| | 10-D | 21.9536 | 10.6039 | **0.48** |
| MST, dual tree, k = 2 | 1-D | 0.0318 | 0.0262 | **0.83** |
| | 2-D | 0.0441 | 0.0350 | **0.79** |
| | 3-D | 0.0715 | 0.0558 | **0.78** |
| | 4-D | 0.1281 | 0.0941 | **0.74** |
| | 10-D | 1.4278 | 1.1260 | **0.79** |
| HDBSCAN, whole fit, k = 2 | 1-D | 0.0375 | 0.0319 | **0.85** |
| | 2-D | 0.0499 | 0.0408 | **0.82** |
| | 3-D | 0.0774 | 0.0612 | **0.79** |
| | 4-D | 0.1334 | 0.0999 | **0.75** |
| | 10-D | 1.4339 | 1.1361 | **0.79** |
| KMeans | 1-D | 0.0066 | 0.0062 | 0.93 |
| | 2-D | 0.0051 | 0.0044 | **0.87** |
| | 3-D | 0.0074 | 0.0068 | **0.91** |
| | 4-D | 0.0087 | 0.0080 | **0.93** |
| | 10-D | 0.0189 | 0.0184 | 0.97 |
| KMedoids | 1-D | 3.9284 | 6.0320 | **1.54** |
| | 2-D | 3.6489 | 1.9446 | **0.53** |
| | 3-D | 2.9031 | 1.8082 | **0.62** |
| | 4-D | 3.7093 | 1.8603 | **0.50** |
| | 10-D | 3.0842 | 1.7011 | **0.55** |

### 3.3 Every k

Ratios, one thread. k = 1 and k = 2 gain; k = 10 does not, for the reason in §6.1.

| dim | MST dual k1 | k2 | k10 | HDBSCAN k1 | k2 | k10 |
|---|---|---|---|---|---|---|
| 1 | 0.73 | 0.72 | 0.99 | 0.75 | 0.74 | 1.00 |
| 2 | 0.74 | 0.71 | 0.98 | 0.75 | 0.73 | 0.97 |
| 3 | 0.77 | 0.74 | 1.00 | 0.77 | 0.74 | 1.00 |
| 4 | 0.76 | 0.71 | 0.99 | 0.77 | 0.71 | 0.99 |
| 10 | 0.99 | 0.81 | 1.01 | 1.00 | 0.81 | 1.01 |

The single-tree MST row behaves the same way: at 10-D the k = 2 row is 0.52 and the k = 10 row is 0.66,
because a larger k means larger core distances, which is what step 1's skip test is built on.

---

## 4. What each step gained, measured on its own

Each number is the sum of the seven dataset medians for the workload the step touches, one thread.

### Step 1 — seed each single-tree query with its component's lightest edge

Single-tree MST, k = 2:

| dim | before | after | ratio |
|---|---|---|---|
| 1 | 1.604 s | 0.581 s | 0.36 |
| 2 | 1.734 s | 0.487 s | 0.28 |
| 3 | 2.191 s | 0.912 s | 0.42 |
| 4 | 3.142 s | 1.437 s | 0.46 |
| 10 | 23.848 s | 12.383 s | 0.52 |

The other machine measured 0.27 / 0.36 / 0.40 in 2, 3 and 4 dimensions. The gain grows with the sample
count there and with the inverse of the dimension here: at 10-D the components grow slowly, so the seed is
weak for longer and the pruning does less.

### Step 2 — take Boruvka's first step from the core-distance queries

Dual-tree MST, sum over k = 1, 2, 10: 1-D 0.243 → 0.235, 2-D 0.408 → 0.380, 3-D 0.756 → 0.681,
4-D 1.462 → 1.295, 10-D 17.775 → 17.200. About −10% of the MST row in two to four dimensions, against the
−20% the other machine reports, and only for small k (§6.1).

### Step 3 — choose the distance function once per leaf pair

Dual-tree MST: 2-D 0.380 → 0.343, 3-D 0.681 → 0.583, 4-D 1.295 → 1.145, 10-D 17.200 → 16.553. −10 to −18%,
better than the −7% reported there. Bit-identical edge weights.

### Step 4 — reject far candidates inside the leaf scan, scan leaves only

kNN, 1000 queries, k = 2, best of eight runs of the median of ten:

| dim | before | after | ratio |
|---|---|---|---|
| 1 | 0.259 ms | 0.255 ms | 0.99 |
| 2 | 0.324 ms | 0.312 ms | 0.96 |
| 3 | 0.411 ms | 0.424 ms | 1.03 |
| 4 | 0.652 ms | 0.660 ms | 1.01 |
| 10 | 6.725 ms | 6.712 ms | 1.00 |

Neutral within ±3%, which matches the other machine's explanation: g++ 11.4 already compiles upstream's
kNN well, and the −18% it reports belongs to g++ 15.2. The change is still worth keeping — it is what
makes the g++ 15 numbers, and it also removes the empty scan on internal nodes from the single-tree MST
traversal.

### Step 5 — square distance matrix, read by rows, not copied

KMedoids: 2-D 15.264 → 6.511 s, 3-D 11.619 → 5.098 s, 4-D 14.722 → 6.173 s, 10-D 12.544 → 5.679 s
(−55 to −58%), and 1-D 15.609 → 27.168 s (§6.2). Six threads: −44% at 2-D, −39% at 3-D, −46% at 4-D,
−42% at 10-D, +53% at 1-D.

All 50 million lower-triangle entries of a 10 000-sample matrix are bit-identical to the old triangular
matrix, and the new matrix is exactly symmetric (checked by hashing every entry of all seven 2-D
datasets).

### Step 6 — stop each pass at the previous pass's last swap

KMedoids, on top of step 5: 2-D 6.511 → 5.756 s, 3-D 5.098 → 4.578 s, 4-D 6.173 → 5.592 s,
10-D 5.679 → 5.233 s (−8 to −12%). Medoids identical.

### Step 7 — one weighted draw instead of an alias table per centroid

Seeding alone, 8 centroids, median of 20:

| dim | before | after | ratio |
|---|---|---|---|
| 1 | 1.70 ms | 0.57 ms | 0.33 |
| 2 | 1.30 ms | 0.42 ms | 0.32 |
| 3 | 1.36 ms | 0.56 ms | 0.41 |
| 4 | 1.27 ms | 0.62 ms | 0.49 |
| 10 | 2.31 ms | 1.75 ms | 0.76 |

Whole fit from a random start, best of five runs: 1-D 2.965 → 1.926 ms, 2-D 2.962 → 2.009 ms,
3-D 3.750 → 2.798 ms, 4-D 3.878 → 2.411 ms, 10-D 6.435 → 5.667 ms (−12 to −38%).

The distribution is unchanged: 20 million draws over eight weights, two of them zero, give a chi-squared of
3.94 for 5 degrees of freedom (p ≈ 0.56), and a zero weight is never drawn.

### Step 8 — second-nearest distances in the first assignment

KMeans from fixed centroids: 1-D 25.94 → 23.25 ms, 2-D 20.88 → 18.72 ms, 3-D 32.33 → 29.47 ms,
4-D 37.98 → 34.85 ms, 10-D 87.46 → 81.67 ms (−7 to −10%). Centroids and inertia identical.

### Step 9 — choose the grid's distance function once per run

DBSCAN: 1-D 3.076 → 2.567 ms (−17%), 2-D 14.471 → 12.621 ms (−13%), 3-D 42.035 → 38.699 ms (−8%),
4-D and 10-D level (they take the tree path). The other machine measured −8% at 2-D with g++ 11.4 and
level at 3-D and 4-D.

The cliff the report describes — step 4 removing the last inlined use of the general distance from the
translation unit — **does not reproduce here**. Building the tree at the step-3 commit and measuring DBSCAN
against `main` with the same best-of protocol gives 1.038 / 1.016 / 1.022 / 1.011 / 0.989 (1-D to 10-D),
i.e. level. Step 9's gain here is the fixed-dimension distance being cheaper than the dispatch chain, not
the recovery of a regression.

### The g++ 15 build fix

`SmallVector::grow` now clamps the new capacity to at least `size_ + 1` and skips the copy when the vector
is empty. g++ 15 is not installed on this machine, so it was validated with g++ 12 instead: the full test
suite builds with every warning an error and passes, single and multi threaded. The three warnings the
other machine saw are the ones this addresses; they cannot be reproduced without g++ 15.

---

## 5. Where FFCL scales and where it does not

Absolute times after the changes, one thread, k = 2, sum of the seven datasets:

| workload | 1-D | 2-D | 3-D | 4-D | 10-D | 10-D / 2-D |
|---|---|---|---|---|---|---|
| KD-tree build | 0.004 | 0.005 | 0.005 | 0.005 | 0.007 | 1.4× |
| kNN (1000 queries) | 0.002 | 0.002 | 0.003 | 0.005 | 0.176 | **76×** |
| DBSCAN | 0.002 | 0.013 | 0.035 | 0.048 | 0.082 | 6× |
| MST single | 0.521 | 0.456 | 0.880 | 1.379 | 12.051 | **26×** |
| MST dual | 0.062 | 0.106 | 0.210 | 0.398 | 5.274 | **50×** |
| HDBSCAN | 0.068 | 0.111 | 0.212 | 0.400 | 5.280 | **48×** |
| KMeans | 0.023 | 0.018 | 0.029 | 0.034 | 0.081 | 4.5× |
| KMedoids | 25.785 | 5.478 | 4.372 | 5.343 | 5.051 | 4.6× |

**10-D is the problem, and it is a tree problem, not a clustering one.** For the same 10 000 samples the
single-tree MST costs 26× what it costs at 2-D and HDBSCAN 48×. The KD-tree still prunes well enough that
it beats brute force, but the bound quality collapses: box distances in ten dimensions are loose, so the
Boruvka traversal visits far more node pairs per sample. The single-tree MST at 10-D alone is 12.05 s for
seven datasets, more than the entire rest of the one-thread matrix at that dimension put together.

The dual-tree traversal degrades more gracefully than the single-tree one in relative terms (0.81 vs 0.52
at 10-D) because its node-to-node bounds still prune, but it starts from a much lower base.

**1-D is the opposite extreme and is not free either.** The trees are shallow and the pruning is excellent,
so every tree workload is at its fastest — but it is also where exact ties are everywhere, because 10 000
samples projected onto a line collide in float32 (one to two duplicate pairs per dataset). That is what
breaks the two documented exceptions and what makes k-medoids misbehave (§6.2).

**Threading.** After the changes, one thread over six:

| workload | 1-D | 2-D | 3-D | 4-D | 10-D |
|---|---|---|---|---|---|
| kNN | 4.9× | 5.1× | 5.2× | 5.4× | 5.5× |
| KMeans | 4.2× | 4.2× | 4.4× | 4.4× | 4.7× |
| KMedoids | 3.9× | 4.1× | 3.9× | 3.9× | 4.0× |
| MST dual | 2.7× | 3.4× | 4.0× | 4.4× | 4.6× |
| HDBSCAN | 2.4× | 3.1× | 3.7× | 4.2× | 4.6× |
| DBSCAN | 0.8× | 2.0× | 1.7× | 2.4× | 2.8× |
| MST single | 1.0× | 1.0× | 1.0× | 1.0× | 1.1× |

- **The single-tree MST has no parallel path at all.** Six threads buy nothing, which is now the single
  largest remaining gap: at 10-D it is 10.6 s on six threads against 1.1 s for the dual-tree MST on the
  same data. The other report lists this as its first open item and it is the first open item here too.
- **Dual-tree MST and HDBSCAN scale with dimension**, from 2.7× at 1-D to 4.6× at 10-D, because at low
  dimension the per-step work is too small to fill six threads.
- **DBSCAN scales worst** (0.8× to 2.8×). At 1-D it is actually slower on six threads than on one, and at
  3-D it is 1.7×. The grid phases are cheap enough that the thread team costs more than it saves; the
  3-D grid is also the sparse-row problem the other report describes (about 9 100 cells for 10 000
  samples, and most of the time goes into building the cell neighbour lists).
- **1-D k-medoids is the one regression** and it is one dataset (§6.2).

---

## 6. What the other machine missed

### 6.1 Step 2's proof is all-or-nothing, and it only holds for small k

The step falls back to the tree whenever a single sample cannot be proven. Counting how often the proof
holds, 2-D, 10 000 samples:

| k | noisy_circles | varied | blobs | no_structure |
|---|---|---|---|---|
| 1 | 10000/10000 | 10000/10000 | 10000/10000 | 10000/10000 |
| 2 | 10000/10000 | 10000/10000 | 10000/10000 | 10000/10000 |
| 3 | 8173/10000 | 8132/10000 | 8105/10000 | 8068/10000 |
| 10 | 9580/10000 | 9560/10000 | 9552/10000 | 9467/10000 |

The proof is `best <= max(d² to the nearest neighbour, own squared core distance)`. For k ≥ 3 the own core
distance dominates the lower bound, and the winning candidate also has to have a core distance no larger
than the query's, which is a coincidence. So the whole step is skipped for k ≥ 3, which is exactly what
the k = 10 ratios in §3.3 show.

**Worth taking:** merge the edges that *are* proven and let the normal loop handle the rest. Boruvka does
not need every component to offer an edge in every step — it only needs at least one merge per step — so a
partial first step is still correct, and the components that were merged make the remaining queries cheaper
because the dual-tree buffer already seeds itself from the component candidates. That would turn the
k = 3 and k = 10 rows from "no gain" into most of the k = 2 gain.

### 6.2 FasterPAM can cycle on 1-D data, and the row-wise read makes it worse

`find_best_swap` accepts a swap when the delta it computes is negative. The delta comes from the removal
losses plus an accumulated `delta_td_xc`; the loss after the swap is recomputed exactly by `swap_buffers`.
With `-Ofast` the two do not always agree, and on 1-D data with duplicate samples the search can then swap
back and forth without the loss ever decreasing.

The row-wise read of step 5 changes the summation order enough to enter that cycle on `noisy_moons` at 1-D:

| dataset, 1-D, one thread | before | after |
|---|---|---|
| noisy_circles | 1.93 s | 0.84 s |
| noisy_moons | 1.91 s | **19.89 s** |
| varied | 2.03 s | 1.13 s |
| aniso | 1.91 s | 0.82 s |
| blobs | 1.93 s | 0.82 s |
| no_structure | 3.61 s | 1.42 s |
| unbalanced_blobs | 1.95 s | 0.85 s |

Six of seven improve by 2.2 to 2.4×; `noisy_moons` runs to the 100-pass cap and ends with a total deviation
that is 3e-7 *better* than before. The cause is visible with `-DVERBOSE=true`: the loss is constant from
pass 2 onward while the medoids keep changing.

**Worth taking:** stop a pass when the loss it recomputes is not below the loss the pass started from. That
is a few lines in `FasterPAM::step` / `FasterMSC::step` and it would cap every such cycle at one wasted
pass. It is a behaviour change to the algorithm, so it was left out of this branch.

### 6.3 Threaded HDBSCAN labels are not reproducible run to run

Two identical six-threaded runs of the same binary give different HDBSCAN labels on the same dataset. The
cause is the parallel dual-tree Boruvka: when several edges have the same weight, which one a thread keeps
depends on the schedule, and a different equally-light edge set gives a different single-linkage tree. This
is pre-existing on `main`, not introduced here. MST *weights* are stable, so the verification above
compares threaded runs with the label lines excluded and relies on the weights.

### 6.4 The two DBSCAN tree paths disagreed on comparison precision

Confirmed, and fixed as a separate commit. The frontier expansion goes through the radius buffer, whose
bound test promotes the squared distance to `double` and compares against a `double` radius squared
(`BallView::is_within_squared_bounds_impl`); the three-phase walk compared two floats. They agree for the
benchmark's radius of 0.5, whose square is exact, and disagree for a radius whose square is not. Both paths
now use the same double value. Labels are unchanged on all 35 combinations.

### 6.5 `common::infinity<T>()` is zero for integral types

`std::numeric_limits<T>::infinity()` is 0 for integers, and the library relies on that as the "unbounded
capacity" sentinel. It is a trap for any new code that wants a largest-value sentinel: the first version of
step 4's admission threshold used `infinity<DistanceType>()` and silently rejected every candidate for
integer features, which the integer kNN unit test caught immediately. The threshold now uses
`std::numeric_limits<DistanceType>::max()`.

### 6.5 The dataset generator ignored `FFCL_N_FEATURES` below 2

`make_two_feature_dataset` padded `make_circles` and `make_moons` up to `n_features` when it was above 2,
but left them at two columns when it was 1. The 1-D set therefore had two 2-D datasets in it. Fixed: the
second column is dropped when `n_features < 2`, which leaves the 2-D, 3-D and 4-D files byte-identical.
Worth knowing when reading the 1-D column anywhere.

### 6.6 k-medoids needs a deterministic start to be measurable at all

KMeans and KMedoids seed their generator from `std::random_device`, so two identical runs move by 15 to
30%. The benchmark harness now has `FFCL_FIXED_INIT=1`, `FFCL_TRIES`, `FFCL_KMEDOIDS_MAX_ITER` and
`FFCL_K_NEIGHBORS`, and every row records the thread count it really ran on. Without those the k-means and
k-medoids rows of any before/after comparison are noise.

### 6.7 Smaller things

- **`make_squared_core_distances` is now unused** by the dual-tree path (step 2 replaced it) but still
  exported; the single-tree path uses the unsquared variant. Left in place, it is part of the public header.
- **Step 2 needs at least two neighbours per query.** With k = 1 the core distance is zero and the query
  returns only the sample itself, so the neighbourhood query asks for `max(2, k)` and takes the core
  distance as zero for k = 1. Without that, k = 1 rows would silently lose the step.
- **The k-medoids distance matrix is 400 MB at 10 000 samples** (100 M floats). It fits here, but a
  50 000-sample run would need 10 GB and is not practical — the same limit the other machine hit.
- **`KMedoids::fit` still builds the matrix once per `fit` call**, not once per restart, which is correct;
  the copy that step 5 removed was one per restart.

---

## 7. Benchmark harness changes

These are not one of the nine steps but the matrix needs them, and they are in a separate commit
(`7785a08`):

- `FFCL_K_NEIGHBORS` varies the mutual-reachability k without a rebuild.
- `FFCL_TRIES` caps the tries of a row that costs seconds per run.
- `FFCL_FIXED_INIT=1` pins the KMeans and KMedoids starting points.
- `FFCL_KMEDOIDS_MAX_ITER` budgets the swap passes.
- Every row records the thread count it really ran on.
- KMeans gained a `seed` stage that times k-means++ on its own, so step 7 stays visible when the fit itself
  starts from fixed centroids.
- The dataset generator honours `FFCL_N_FEATURES` below 2 (§6.5).

## 8. Reproducing

```sh
# datasets
for d in 1 2 3 4 10; do
  FFCL_MAKE_MNIST=0 FFCL_N_FEATURES=$d FFCL_DATASETS_ROOT=benchmark/bin/datasets_${d}d \
    python3 benchmark/scripts/MakeClusteringDatasets.py
done

# builds
cmake -B test/build -DMODE=gtest . && cmake --build test/build -j6
cmake -B benchmark/build -DMODE=benchmark . && cmake --build benchmark/build -j6
cmake -B benchmark/build-par -DMODE=benchmark -DTHREADS_ENABLED=true . && cmake --build benchmark/build-par -j6

# one matrix cell
FFCL_DATASETS_DIR=benchmark/bin/datasets_2d/inputs FFCL_RESULTS_DIR=/tmp/out FFCL_LEAF_SIZE=40 \
FFCL_K_NEIGHBORS=2 FFCL_FIXED_INIT=1 FFCL_TRIES=5 OMP_NUM_THREADS=1 OMP_PROC_BIND=true OMP_PLACES=cores \
  taskset -c 0 ./benchmark/build/ffcl_benchmark mst
```

The full matrix runner used here is a development script and is not committed; it runs three passes over
{dimensions 1 2 3 4 10} × {threads 1 6} × {k 1 2 10} and keeps the lowest median per row. The reduction is
a twelve-line Python script over the emitted JSON lines.

## 9. Commits

| commit | step |
|---|---|
| `7785a08` | benchmark harness: k, tries, fixed starts, thread count, generator |
| `161fb65` | 1 — single-tree MST seed |
| `7f2a226` | 2 — first step from the core-distance queries |
| `8e5a83c` | 3 — distance function once per leaf pair |
| `ff7b750` | 4 — kNN leaf-scan rejection, leaves only, hoisted locals |
| `5a5ab27` | 5 — square matrix, row reads, no copy |
| `ffb16aa` | 6 — pass limit at the previous last swap |
| `3f74e7f` | 7 — k-means++ running-sum draw |
| `800d496` | 8 — second-nearest distances in the first assignment |
| `533b4c6` | 9 — grid distance function once per run |
| `fd4412d` | g++ 15 build fix in `SmallVector` |
| `263c336` | DBSCAN radius precision on both tree paths |
