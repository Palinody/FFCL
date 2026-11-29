# FFCL

**FFCL**: **F**lexible and (probably not the) **f**ast(est) c++ **c**lustering **l**ibrary.

- [Where things are](#where-things-are)
- [Architecture](#architecture)
- [Features](#features)
- [Installation](#installation)
- [Compiling](#compiling)
- [How to use](#how-to-use)
- [Benchmark results](benchmark/README.md)
- [Multi-dimension, all-library matrix](benchmark_references/README.md)

## Where things are

```
include/ src/            the library (header-only; src/ holds one translation unit)
test/                   fast functional unit tests, mirroring include/ffcl
benchmark/              dataset-driven measurements of FFCL, tables in benchmark/README.md
benchmark_references/   the comparison against other libraries: clones, adapters, scripts and the
                        tables in benchmark_references/README.md
build/                  the library build
test/build/             the test build
benchmark/build/        the benchmark build
benchmark_references/build/  the reference build
```

The unit tests are the place to check correctness. `benchmark/` measures FFCL on real datasets and
reports FFCL numbers only; `benchmark_references/` is the only place another library appears, and holds
the FFCL-versus-references comparison. See [benchmark/README.md](benchmark/README.md) for the FFCL
tables and [benchmark_references/README.md](benchmark_references/README.md) for the multi-dimension
comparison against pico_tree, ArborX, mlpack, pdbscan, pargeo, nanoflann, FLANN, sklearn, scipy and
hdbscan.

## Architecture

FFCL is a **header-only C++17** library (`include/ffcl/**/*.hpp`) built around one idea: every clustering
algorithm that needs neighborhood information talks to a *searcher* over an *indexer* (a `KDTree`), never to
the raw dataset. `CMakeLists.txt` only wraps the headers into a `SHARED` library target (or into the benchmark /
gtest executables), and OpenMP is the only hard dependency.

The code is organized in four layers plus a tooling layer:

| Layer | Namespace | Responsibility |
| --- | --- | --- |
| Common | `ffcl::common` | `Utils`, `Timer`, distances, statistics, sorting, random distributions/sampling, linear algebra, silhouette method |
| Data structures | `ffcl::datastruct` | feature containers, bounding volumes, `UnionFind`, pairwise distance matrices, `KDTree`, cluster trees, MST / Boruvka |
| Search engine | `ffcl::search` | `Searcher` facade, single-tree and dual-tree traversals, pruning buffers |
| Clustering | `ffcl` | `DBSCAN`, `HDBSCAN`, `KMeans`, `KMedoids` |
| Tooling | — | `benchmark/` (datasets, measurements, result tables), `test/` (unit tests) |

### Layered view

```mermaid
flowchart LR
    subgraph L0["Tooling"]
        direction TB
        TB["benchmark/<br/>MODE=benchmark<br/>datasets · measurements · tables"]
        TG["test/<br/>MODE=gtest<br/>unit tests"]
    end

    subgraph L4["Clustering algorithms — ffcl"]
        direction TB
        DB["DBSCAN<br/>radius queries"]
        HDB["HDBSCAN<br/>MST + cluster trees"]
        KM["KMeans<br/>Lloyd · Hamerly · KMeans++ init"]
        KMD["KMedoids<br/>FasterPAM · FasterMSC · PAMBuild"]
    end

    subgraph L3["Search engine — ffcl::search"]
        direction TB
        SEA["Searcher<br/>facade over an indexer"]
        TT["TreeTraverser<br/>single-tree and dual-tree traversal"]
        BUF["buffers (CRTP StaticBuffer)<br/>Unsorted · WithMemory<br/>WithUnionFind · EdgesBuffer"]
    end

    subgraph L2["Data structures — ffcl::datastruct"]
        direction TB
        KDT["KDTree · KDNodeView<br/>axis selection + splitting policies"]
        BOUND["bounds/<br/>AABB · AABBWithCentroid · Ball<br/>UnboundedBall · segment bounds"]
        GRAPH["graph/spanning_tree/<br/>Edge · MinimumSpanningTree<br/>MSTBuilder · CoreDistances · Boruvka"]
        CLT["tree/<br/>SingleLinkageClusterTree<br/>CondensedClusterTree"]
        MISC["UnionFind · FeaturesVector<br/>FeaturesMask · PairwiseDistanceMatrix"]
    end

    subgraph L1["Common utilities — ffcl::common"]
        direction TB
        MA["math/<br/>Distances · Statistics · Sorting<br/>Distributions · Sampling · Silhouette"]
        UT["Utils · Timer"]
    end

    TB --> L4
    TG --> L4
    L4 --> L3
    L3 --> L2
    L2 --> L1
    HDB --> GRAPH
    HDB --> CLT
    SEA -.->|"traverses"| KDT
    BUF -.->|"prunes with"| BOUND
```

### HDBSCAN pipeline (the most involved path)

```mermaid
flowchart LR
    A["samples + indices<br/>n_samples × n_features"] --> B["KDTree build<br/>bucket_size · max_depth · feature_mask<br/>axis selection + splitting policies"]
    B --> C["Searcher over the KDTree"]
    C --> D["core distances<br/>k-NN radius per sample"]
    D --> E{"Boruvka loop<br/>while components > 1"}
    E --> F["dual-tree traversal<br/>EdgesBuffer + UnionFind pruning<br/>k shortest inter-component edges"]
    F --> G["MSTBuilder.merge_components<br/>UnionFind merge"]
    G --> E
    E -->|single component| H["MinimumSpanningTree<br/>sorted edge list"]
    H --> I["SingleLinkageClusterTree<br/>dendrogram from the MST"]
    I --> J["CondensedClusterTree<br/>min_cluster_size · return_leaf_nodes<br/>allow_single_cluster"]
    J --> K["cluster labels"]
```

Key entry points:

- `ffcl::datastruct::KDTree<IndicesIterator, SamplesIterator>` — recursive build that only rearranges the
  *indices* range (the sample buffer is never copied); bounds are `AABBWithCentroid` over
  `LowerBoundAndUpperBound` segments, and it can be serialized to JSON (rapidjson) for inspection/plotting.
  Like mlpack/hdbscan, the **leaves own all the samples**: an internal node keeps only its pivot index
  (`pivot_index_`) for query routing and its `indices_range_` is empty, the pivot itself lives at the end of
  the left child range. This is what lets the dual-tree traversal descend a single side per call and reach
  every leaf/leaf combination exactly once.
- `ffcl::search::buffer::EdgesBuffer` — per-node caches (component membership, bounds limits, minimum core
  distance) are flat vectors indexed by `node_id()`, not hash maps keyed by node pointer.

> **Parallelism.** `-DTHREADS_ENABLED=true` parallelises the independent loops: the core-distance kNN
> queries and the dual-tree Boruvka step (which is split over disjoint query leaves, one `EdgesBuffer` per
> thread, reduced and merged sequentially). `BoruvkasAlgorithm::Options::parallel_execution(false)` forces the
> sequential step. At n = 50 000 the Boruvka step is ~6x faster with 6 threads and produces a bit-identical
> MST weight multiset.
>
> **Bucket size.** A dual-tree traversal wants *small* buckets: the node level bound prune only pays off
> when the nodes are tight. `sqrt(n_samples)` (the value used by the older tests) is a good bucket size for
> the single-tree kNN path but a poor one for `make_tree_2` — at n = 50 000 it is ~2.2x slower than
> `sqrt(n_samples) / 3`, which is what hdbscan uses internally for its Boruvka tree
> (`leaf_size // 3`). The tests and benchmarks use `sqrt(n_samples) / 3` (clamped to 16).
- `ffcl::search::Searcher<Indexer>` — the single entry point used by all algorithms: `operator()` for
  k-NN / radius queries and `dtt_shortest_edge` for dual-tree edge queries.
- `ffcl::search::buffer::*` — CRTP static-polymorphic buffers. The buffer *is* the query: it carries the bound
  (unbounded ball, ball with radius, …) and the pruning rule (`WithUnionFind` skips same-component samples,
  `EdgesBuffer` keeps a per-component priority queue of shortest edges).
- `ffcl::BoruvkasAlgorithm` — `make_tree` (single-tree steps, optional core distances) and `make_tree_2`
  (dual-tree steps, the path HDBSCAN uses).
- `ffcl::HDBSCAN::predict` — Boruvka MST → single linkage tree → condensed tree → labels.

### Directory map

```
include/ffcl/
├── common/            Utils, Timer, math/{heuristics,statistics,random,linear_algebra,algorithms}
├── datastruct/        bounds/, tree/{kdtree,single_linkage_cluster_tree,condensed_cluster_tree},
│                      graph/spanning_tree/, matrix/, vector/, UnionFind.hpp
├── search/            Search.hpp, TreeTraverser.hpp, ClosestPairOfSamples.hpp,
│                      buffer/{StaticBuffer,Unsorted,WithMemory,WithUnionFind,EdgesBuffer}
├── dbscan/            DBSCAN.hpp
├── hdbscan/           HDBSCAN.hpp
├── kmeans/            KMeans.hpp, Lloyd.hpp, Hamerly.hpp, KMeansPlusPlus.hpp, KMeansUtils.hpp
└── kmedoids/          KMedoids.hpp, FasterPAM.hpp, FasterMSC.hpp, PAMBuild.hpp, PAMUtils.hpp
include/rapidjson/     vendored JSON parser (KDTree / cluster-tree serialization)
benchmark/             FFCL benchmark sources and scripts (see benchmark/README.md)
benchmark_references/  reference libraries, adapters and comparison tables
                       (see benchmark_references/README.md)
test/                  gtest sources + fixtures (MODE=gtest)
```

## Features

- ### HDBSCAN (kdtree)
  - HDBSCAN
  - CondensedClusterTree
  - SingleLinkageTree
  - BoruvkasAlgorithm 

- ### DBSCAN (kdtree)

  - DBSCAN [original paper](https://www2.cs.uh.edu/~ceick/7363/Papers/dbscan.pdf) | [used algorithm (sequential only)](https://arxiv.org/pdf/2103.05162.pdf)

- ### KMedoids

  - FasterMSC [paper](https://arxiv.org/pdf/2209.12553.pdf) | [author's repo](https://github.com/kno10/rust-kmedoids)
  - FasterPAM [paper](https://arxiv.org/pdf/2008.05171.pdf) | [author's repo](https://github.com/kno10/rust-kmedoids)

- ### KMeans

  - Lloyd
  - Hamerly [paper](https://epubs.siam.org/doi/pdf/10.1137/1.9781611972801.12) | [authors' repo](https://github.com/ghamerly/fast-kmeans)


- ### Containers
  - `KDTree` is currently used for `DBSCAN`
    - Options
      - `bucket_size(ssize_t)`: the maximum number of samples that a leaf node can contain
      - `max_depth(ssize_t)`: the maximum recursion depth of the tree. The `max_depth` takes priority over `bucket_size`, meaning that if the maximum recursion depth cannot be satisfied without violating the bucket size condition, the latter may not be fulfilled.
      - `axis_selection_policy`: `HighestVarianceBuild` (default) or `MaximumSpreadBuild`. Custom policies can be implmented and used.
      - `feature_mask({feature_index_0, feature_index_1, ..., feature_index_n})`: dynamic feature mask used the select the features of interest for the axis selection procedure during the build phase. The feature indices can be specified in any order, as long as `0 <= feature_index_j < n_features`. Duplicates feature indices should result in valid results but it would bias the axis selection procedure and thus defeat its purpose.
      - `splitting_rule_policy`: `QuickselectMedianRange` (default): quickselect median selection strategy for partitioning the children leaves around the pivot median value of the binary tree.
  - `LowerTriangleMatrixPrecomputedPairwiseDistances` currently used for the pairwise distance values that can be buffered for `KMedoids`.

- ### Distance functions

  - euclidean
  - manhattan
  - cosine similarity
  - levenstein

- ### initialization

  - random uniform
  - spatial uniform
  - pam::build
  - kmeans++

- ### Selecting the number of clusters

  - silhouette method

## Installation

```sh
cd <your_repo>
git clone <this_repo>
```

## Compiling

### 1) As a library

```sh
cmake -B build .
cmake --build build
```

This creates `libffcl.so` in `build/`. FFCL is header-only, so you can also just add `include/` to
your include path.

### 2) To run the unit tests

```sh
cmake -B test/build -DMODE=gtest .
cmake --build test/build -j"$(nproc)"
ctest --test-dir test/build
```

The suite is fast (well under a second) and covers the library function by function.

### 3) To run the benchmark

The benchmark is a separate build mode and measures FFCL only.

```sh
python3 benchmark/scripts/MakeClusteringDatasets.py   # -> benchmark/bin/datasets/
cmake -B benchmark/build -DMODE=benchmark .
cmake --build benchmark/build -j"$(nproc)"
./benchmark/build/ffcl_benchmark all                  # -> benchmark/bin/results/ffcl.json
python3 benchmark/scripts/make_tables.py              # -> benchmark/README.md
```

`./benchmark/build/ffcl_benchmark` also accepts a single stage: `kdtree`, `mst`, `hdbscan`, `dbscan`,
`kmeans`, `kmedoids`. The resulting tables, the machine they were measured on and the exact settings
are in [benchmark/README.md](benchmark/README.md).

### 4) The reference comparison

`benchmark_references/` is a standalone CMake project. It clones the reference libraries next to its
own sources (they are gitignored), builds one adapter per library and merges their measurements with
the FFCL ones. See [benchmark_references/README.md](benchmark_references/README.md) for the tables and
the exact commands.

### 5) CMake options

- `-DMODE="gtest"` — build the unit tests
- `-DMODE="benchmark"` — build the benchmark
- `-DVERBOSE=true` — print the per-stage timings
- `-DTHREADS_ENABLED=true` — parallelise the independent loops with OpenMP

## How to use

### DBSCAN

#### Practical example using one of the autogenerated datasets

```c
fs::path filename = "unbalanced_blobs.txt";

// flattened vector: std::vector<dType>
std::vector<dType> data = load_data<dType>(inputs_folder_ / filename, ' ');
// the number of features is needed to use the flattened vector
const std::size_t n_features = get_num_features_in_file(inputs_folder_ / filename);
const std::size_t n_samples  = common::get_n_samples(data.begin(), data.end(), n_features);
// the vector of indices that will be rearranged by the indexer: {0, 1, ..., n_samples-1}
auto indices = generate_indices(n_samples);

/*
unfortunately those aliases will be needed if you want to explicitly specify axis selection or splitting rule algorithms as options.
The default ones are currently based on a quickselect median selection strategy for the split and the highest variance with a sampling rate of 0.1 for the axis selection.
You can also implement your own custom policies.

axis_selection_policy: HighestVarianceBuild (default), MaximumSpreadBuild, CycleThroughAxesBuild
splitting_rule_policy: QuickselectMedianRange (default)
*/
using IndicesIterator         = decltype(indices)::iterator;
using SamplesIterator         = decltype(data)::iterator;
using OptionsType             = ffcl::datastruct::KDTree<IndicesIterator, SamplesIterator>::Options;
using AxisSelectionPolicyType = kdtree::policy::MaximumSpreadBuild<IndicesIterator, SamplesIterator>;
using SplittingRulePolicyType = kdtree::policy::QuickselectMedianRange<IndicesIterator SamplesIterator>;


// KDTree will only rearrange the 'indices' container. The 'data' container remains unchanged.
auto kdtree = ffcl::datastruct::KDTree(indices.begin(),
                                              indices.end(),
                                              data.begin(),
                                              data.end(),
                                              n_features,
                                              OptionsType()
                                                  .bucket_size(std::sqrt(n_samples))
                                                  .max_depth(std::log2(n_samples))
                                                  .axis_selection_policy(AxisSelectionPolicyType{}.feature_mask({0, 1}))
                                                  .splitting_rule_policy(SplittingRulePolicyType{})


auto dbscan = ffcl::DBSCAN<dType>();
// radius: 'epsilon' in DBSCAN paper
// min_samples_in_radius: 'minPts' in DBSCAN paper
dbscan.set_options(ffcl::DBSCAN<dType>::Options().radius(2).min_samples_in_radius(5));
// returns a vector of labels that describe each sample of the data described by the following vector
// label[sample_index] <-> std::vector(data.begin() + sample_index * n_features, data.begin() + sample_index * n_features + n_features]
const auto predictions = dbscan.predict(kdtree);
```


### KMeans

#### Example with kmeans++ initialization

```c
using KMeans = ffcl::KMeans<float>;

const std::size_t n_features = 3;
// input_data.size() / n_features -> n_samples (4 in this case)
std::vector<float> input_data = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12};
// must be less than n_samples
const std::size_t n_centroids = 2;

const auto centroids_init = ffcl::kmeansplusplus::make_centroids(input_data.begin(), input_data.end(), n_features, n_centroids))
// initializing the centroids manually is optional
auto kmeans = KMeans(n_centroids, n_features, centroids_init);

const auto centroids = kmeans.fit(input_data.begin(), input_data.end());
```

### KMedoids

#### Simple example

```c
using KMedoids = ffcl::KMedoids<float>;

const std::size_t n_features = 3;
// input_data.size() / n_features -> n_samples (4 in this case)
std::vector<float> input_data = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12};
// must be less than n_samples
const std::size_t n_medoids = 2;

auto kmedoids = KMedoids(n_medoids, n_features);
// swap medoids and returns the centroids
const auto centroids = kmedoids.fit(input_data.begin(), input_data.end());
```

#### Complete example

```c
#include "ffcl/kmedoids/KMedoids.hpp"
// dType: type of the training samples
// true: PrecomputePairwiseDistanceMatrix (set to true by default)
using KMedoids = ffcl::KMedoids<SomeDataType, true>;

const std::size_t n_features = 3;
// input_data.size() / n_features -> n_samples (4 in this case)
std::vector<float> input_data = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12};
// each elements of the labels vector maps to a sample from input_data
std::vector<std::size_t> labels = {0, 0, 2, 1};
// 3 for class 0, 1 and 2 from the labels vector
const auto n_classes = 3;
// must be less than n_samples
const std::size_t n_medoids = 2;

auto kmedoids = KMedoids(n_medoids, n_features);
// set the options. The ones presented in this example are the same as the ones by default and provide no change
kmedoids.set_options(KMedoids::Options().max_iter(100).early_stopping(true).patience(0).n_init(1));

// Fit the data (inputs_first, inputs_last) with a PAM algorithm. Default: ffcl::FasterPAM
const auto centroids = kmedoids.fit<ffcl::FasterMSC>(input_data.begin(), input_data.end());

// map each data sample to its medoid
const std::vector<std::size_t> predictions = kmedoids.predict(input_data.begin(), input_data.end());
```

### Silhouette method

#### Example: select the best number of centroids/medoids k in a range

```c
std::size_t k_min = 2;
std::size_t k_max = 10;

std::vector<float> scores(k_max - k_min);

// range n_centroids/n_medoids in [2, 10[
for (std::size_t k = k_min; k < k_max; ++k) {
    // use any clustering algorithm that better suits your use case
    common::clustering::KMeans<dType> kmeans(k, n_features);
    // fit the centroids (or medoids if it was KMedoids)
    kmeans.fit(data.begin(), data.end());
    // map the samples to their closest centroid/medoid
    const auto predictions = kmeans.predict(data.begin(), data.end());
    // compute the silhouette scores for each sample
    const auto samples_silhouette_values =
        math::heuristics::silhouette(data.begin(), data.end(), n_features, predictions.begin(), predictions.end());

    // get the average score
    const auto mean_silhouette_coefficient = math::heuristics::get_average_silhouette(
        samples_silhouette_values.begin(), samples_silhouette_values.end());
    // accumulate the current scores
    scores[k - k_min] = mean_silhouette_coefficient;
}
// find the k corresponding to the number of centroids/medoids k with the best average silhouette score
const auto best_k = k_min + math::statistics::argmax(scores.begin(), scores.end())
```
