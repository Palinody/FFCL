# FFCL

**FFCL** is a header-only C++17 clustering library. Everything is templated on random-access
iterators, so it runs on a flat `std::vector` of any coherent value type — integers as well as
`float` or `double` — and never copies your samples. There is nothing to link beyond a C++17
compiler and, optionally, OpenMP.

It covers the whole path from a spatial index to labels: a KD-tree with pluggable axis-selection
and splitting policies, k-nearest-neighbour and radius search with pruning buffers, DBSCAN,
HDBSCAN, KMeans, KMedoids, a Borůvka minimum spanning tree over mutual reachability, and the
silhouette method.

## Where things are

```
include/ src/                the library (header-only; src/ holds one translation unit)
test/                        fast functional unit tests, mirroring include/ffcl
benchmark/                   FFCL on its own: measurements, tables in benchmark/README.md
benchmark_references/        the comparison against other libraries: clones, adapters, scripts
                             and the tables in benchmark_references/README.md
build/                       the library build
test/build/                  the test build
benchmark/build/             the benchmark build (serial)
benchmark/build-par/         the benchmark build with OpenMP
benchmark_references/build/  the reference build
```

`benchmark/` measures FFCL and reports FFCL numbers only. `benchmark_references/` is the only place
another library appears, and holds the comparison.

## What it provides

| Component | What you get |
| --- | --- |
| KD-tree | `datastruct::KDTree` built over an index range only; the sample buffer is never copied. Axis selection `HighestVarianceBuild` (default), `MaximumSpreadBuild`, `CycleThroughAxesBuild`; splitting `QuickselectMedianRange` (default), `MidpointRange`. Both are policy classes you can replace, and an optional feature mask restricts the axes considered. |
| Search | `search::Searcher` over an indexer: k-NN, radius and dual-tree edge queries. The CRTP buffers (`Unsorted`, `WithMemory`, `WithUnionFind`, `EdgesBuffer`) carry the bound and the pruning rule. |
| DBSCAN | Grid-accelerated for up to 3 features, tree traversal above that. |
| HDBSCAN | Borůvka MST over mutual reachability → single linkage tree → condensed tree → flat labels. |
| KMeans | `Lloyd`, `Hamerly` (default), k-means++ initialisation. |
| KMedoids | `FasterPAM` (default), `FasterMSC`, `pam::build` initialisation. |
| MST | `BoruvkasAlgorithm::make_tree` (single-tree) and `make_tree_2` (dual-tree). |
| Silhouette | Per-sample scores and their mean, for choosing k. |
| Containers and bounds | `UnionFind`, `ConcurrentUnionFind`, `FeaturesVector`, `FeaturesMask`, `PairwiseDistanceMatrix`, `SmallVector`, `SparseGrid`; `AABB`, `AABBWithCentroid`, `Ball`, `UnboundedBall`. |

## Architecture

```mermaid
flowchart TB
    subgraph ALGO["ffcl — clustering algorithms"]
        DB["DBSCAN"]
        HDB["HDBSCAN"]
        KM["KMeans"]
        KMD["KMedoids"]
    end

    subgraph SEARCH["ffcl::search — traversal and pruning"]
        SEA["Searcher"]
        TT["TreeTraverser"]
        BUF["buffers<br/>Unsorted · WithMemory<br/>WithUnionFind · EdgesBuffer"]
    end

    subgraph DATA["ffcl::datastruct — index and containers"]
        KDT["KDTree · KDNodeView"]
        POL["policies<br/>axis selection · splitting rule"]
        BND["bounds<br/>AABB · Ball · UnboundedBall"]
        GR["MST · Boruvka<br/>CoreDistances"]
        CT["SingleLinkage / Condensed<br/>cluster trees"]
        CNT["UnionFind · FeaturesVector<br/>PairwiseDistanceMatrix"]
    end

    subgraph COMMON["ffcl::common — utilities"]
        MATH["math/<br/>distances · statistics · sorting<br/>sampling · silhouette"]
        UTIL["Utils · Timer · Parallel"]
    end

    ALGO --> SEARCH
    SEARCH --> DATA
    DATA --> COMMON
    HDB --> GR
    HDB --> CT
    SEA -.-> TT
    SEA -.-> BUF
    KDT -.-> POL
    KDT -.-> BND
```

- **`common`** — distances, statistics, sorting, sampling, silhouette, `Timer`, OpenMP helpers.
- **`datastruct`** — the index, its policies and bounds, spanning trees, cluster trees, containers.
- **`search`** — one facade plus the traversals and buffers that decide which nodes a query visits.
- **`ffcl`** — the four clustering algorithms, each a thin layer over a searcher.

### HDBSCAN, the most involved path

```mermaid
flowchart LR
    A["samples + indices"] --> B["KDTree build"]
    B --> C["core distances<br/>k-NN radius"]
    C --> D["Boruvka MST<br/>mutual reachability"]
    D --> E["single linkage tree<br/>dendrogram from the MST"]
    E --> F["condensed tree<br/>min_cluster_size"]
    F --> G["flat cluster labels"]
```

## Building

The root `CMakeLists.txt` drives every build through `-DMODE`; only the reference suite is a separate
project.

```sh
# the library -> build/libffcl.so
cmake -B build . && cmake --build build -j

# the unit tests -> test/build/
cmake -B test/build -DMODE=gtest . && cmake --build test/build -j
ctest --test-dir test/build

# the FFCL benchmark -> benchmark/build/
cmake -B benchmark/build -DMODE=benchmark . && cmake --build benchmark/build -j

# the same benchmark with OpenMP, for the threaded rows -> benchmark/build-par/
cmake -B benchmark/build-par -DMODE=benchmark -DTHREADS_ENABLED=true . && cmake --build benchmark/build-par -j

# the reference suite -> benchmark_references/build/
cmake -S benchmark_references -B benchmark_references/build
cmake --build benchmark_references/build -j
```

FFCL is header-only, so adding `include/` to your include path is enough; the shared target exists to
give the headers a compiled artifact.

Options: `-DTHREADS_ENABLED=true` parallelises the independent loops with OpenMP, `-DVERBOSE=true`
prints the per-stage timings.

Benchmark datasets are generated, not versioned:

```sh
python3 benchmark/scripts/MakeClusteringDatasets.py   # -> benchmark/bin/datasets/
```

## Using it

The tree only rearranges the index range, so `data` and `indices` must outlive it.

```cpp
#include "ffcl/datastruct/tree/kdtree/KDTree.hpp"
#include "ffcl/dbscan/DBSCAN.hpp"
#include "ffcl/hdbscan/HDBSCAN.hpp"
#include "ffcl/kmeans/KMeans.hpp"

#include <cstddef>
#include <numeric>
#include <vector>

using dType = float;
const std::size_t n_features = 2;
std::vector<dType> data = {/* n_samples * n_features, row-major */};

std::vector<std::size_t> indices(data.size() / n_features);
std::iota(indices.begin(), indices.end(), std::size_t{0});

using IndicesIterator = decltype(indices)::iterator;
using SamplesIterator = decltype(data)::iterator;
using Indexer         = ffcl::datastruct::KDTree<IndicesIterator, SamplesIterator>;

auto make_indexer = [&] {
    return Indexer(indices.begin(), indices.end(), data.begin(), data.end(), n_features,
                   Indexer::Options().bucket_size(16).max_depth(8));
};
```

### DBSCAN

```cpp
auto dbscan = ffcl::DBSCAN<Indexer>();
dbscan.set_options(ffcl::DBSCAN<Indexer>::Options().radius(2.0f).min_samples(3));

const std::vector<std::size_t> labels = dbscan.predict(make_indexer());
// labels[i] is the cluster of sample i; label 0 is noise
```

### HDBSCAN

```cpp
auto hdbscan = ffcl::HDBSCAN<Indexer>();
hdbscan.set_options(ffcl::HDBSCAN<Indexer>::Options().k_nearest_neighbors(2).min_cluster_size(4));

const std::vector<std::size_t> labels = hdbscan.predict(make_indexer());
```

### KMeans

```cpp
auto kmeans = ffcl::KMeans<dType>(2);  // 2 centroids
kmeans.set_options(ffcl::KMeans<dType>::Options().n_init(10));

const std::vector<dType>       centroids = kmeans.fit(data.begin(), data.end(), n_features);
const std::vector<std::size_t> labels    = kmeans.predict(data.begin(), data.end(), n_features);
```

`ffcl::KMedoids<dType>(2).fit(data.begin(), data.end(), n_features)` returns medoid indices rather
than centroids; its `predict` returns labels the same way.

## Where the results are

- [`benchmark/README.md`](benchmark/README.md) — FFCL's own numbers on the generated 2-D datasets.
- [`benchmark_references/README.md`](benchmark_references/README.md) — the multi-dimension matrix
  against the other libraries FFCL is compared with.

Each file is regenerated from the raw JSON by the script next to it, so it records the machine and
the exact settings of the run it describes.

## Requirements and caveats

- **C++17**, no dependencies other than the vendored `rapidjson` used for tree serialization.
- **OpenMP** is linked by the CMake target; the headers only use it with `-DTHREADS_ENABLED=true`.
- Release builds use `-Ofast -march=native`. `-Ofast` implies `-ffast-math`, so do not compare
  floating-point results for exact equality.
- **`k` counts the sample itself.** `k_nearest_neighbors(2)` is the distance to the nearest *other*
  sample; `k = 1` gives all-zero core distances. DBSCAN's `min_samples` is the opposite convention:
  it counts the *other* samples in the radius, because the query buffer already contains the sample.
- **The ranking metric follows the feature type.** Floating-point features are ranked by squared
  Euclidean distance, integral features by squared Manhattan distance.
- `predict` takes the indexer by rvalue reference and consumes it.
