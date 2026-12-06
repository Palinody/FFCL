# FFCL

**FFCL** is a header-only C++17 clustering library built with robotics in mind, so it is tuned for
the 2- and 3-dimensional data that point clouds, laser scans and localisation pipelines produce — and
it stays correct and fast up to 4 dimensions and beyond.

It is a **competitive** library. On the workloads measured in
[`benchmark_references/README.md`](benchmark_references/README.md) it is among the best of the seven
reference implementations it is compared against: first on full HDBSCAN at every dimension, first or
second on DBSCAN, and within about 1.2x of the fastest library on the minimum spanning tree. It is
behind on raw KD-tree construction and single-threaded k-nearest-neighbour queries, where specialised
header-only trees still win.

Treat those rankings as indicative rather than absolute. **Deciding which clustering library is
"best" is genuinely hard, because the answer depends on the distribution of the data** — density,
dimension, cluster shape, duplicates, and whether the workload is a build, a query or a full
clustering. The tables in [`benchmark/README.md`](benchmark/README.md) report FFCL alone across seven
dataset shapes; [`benchmark_references/README.md`](benchmark_references/README.md) reports the
side-by-side comparison, with the exact settings, so you can judge whether your own data resembles
any of them.

Everything is templated on **random-access iterators**, so any contiguous 2-D buffer you already hold
is accepted directly: a `std::vector`, a raw `float*` from a sensor or a point-cloud library, an
`Eigen::Matrix`'s `data()`. All an algorithm needs is a `begin`, an `end` and the number of features —
there is no conversion step and your samples are never copied. Any coherent value type works,
integers as well as `float` or `double`. There is nothing to link beyond a C++17 compiler and,
optionally, OpenMP.

It covers the whole path from a spatial index to labels: a KD-tree with pluggable axis-selection and
splitting policies, k-nearest-neighbour and radius search with pruning buffers, DBSCAN, HDBSCAN,
KMeans, KMedoids, a Borůvka minimum spanning tree over mutual reachability, and the silhouette method.

## Where things are

```
include/ src/                the library (header-only; src/ holds one translation unit)
test/                        fast functional unit tests, mirroring include/ffcl
benchmark/                   FFCL on its own: measurements, tables in benchmark/README.md
benchmark_references/        the comparison against other libraries: clones, adapters, scripts
                             and the tables in benchmark_references/README.md
```

`benchmark/` measures FFCL and reports FFCL numbers only; `benchmark_references/` is the only place
another library appears.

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
# the FFCL benchmark, with OpenMP for the threaded rows -> benchmark/build/
cmake -B benchmark/build -DMODE=benchmark -DTHREADS_ENABLED=true . && cmake --build benchmark/build -j
# the reference suite -> benchmark_references/build/
cmake -S benchmark_references -B benchmark_references/build
cmake --build benchmark_references/build -j
```

Options: `-DTHREADS_ENABLED=true` parallelises the independent loops with OpenMP, `-DVERBOSE=true`
prints the per-stage timings. Benchmark datasets are generated, not versioned, one directory per
(samples, features) cell:

```sh
for n in 10000 5000; do
  for d in 1 2 3 4 10; do
    FFCL_MAKE_MNIST=0 FFCL_N_SAMPLES=$n FFCL_N_FEATURES=$d \
      FFCL_DATASETS_ROOT=benchmark/bin/datasets_n${n}_${d}d \
      python3 benchmark/scripts/MakeClusteringDatasets.py
  done
done
```

The reference suite needs the third-party libraries under `benchmark_references/`, which are
gitignored and absent from a fresh clone. `benchmark_references/scripts/install_references.sh`
fetches and builds them; Kokkos and ArborX are compiled from source and take a long time. See
[`benchmark_references/README.md`](benchmark_references/README.md).

## Add it to your own project

FFCL is header-only: clone it, point the compiler at `include/`, and there is nothing to build or
link.

```sh
git clone <repo> ffcl
g++ -std=c++17 -Ofast -march=native -Iffcl/include my_program.cpp
```

`-Iffcl/include` is the whole integration. `src/ffcl.cpp` only gives the shared-library target a
translation unit and a version symbol; a consumer of the headers never compiles or links it. Add
`-fopenmp -DTHREADS_ENABLED=true` for the OpenMP loops — without them every helper is sequential.

Your samples do not have to live in a `std::vector`. Anything contiguous and random-access works, so
a buffer you already own is passed as it is:

```cpp
float*          points     = sensor_buffer;      // x0 y0 x1 y1 ... row-major
const std::size_t n_samples  = sensor_count;
const std::size_t n_features = 3;

auto indices = std::vector<std::size_t>(n_samples);
std::iota(indices.begin(), indices.end(), std::size_t{0});

float* const last = points + n_samples * n_features;

auto indexer = ffcl::datastruct::KDTree(indices.begin(), indices.end(),
                                        points, last, n_features);
```

The same holds for the algorithms that take samples without an indexer:
`kmeans.fit<ffcl::Lloyd>(points, last, n_features)`. Only the index array is the library's own
storage; the samples stay where they are.

`<ffcl.hpp>` pulls in everything; for one algorithm only, use its umbrella: `<ffcl/kmeans.hpp>`,
`<ffcl/dbscan.hpp>`, `<ffcl/hdbscan.hpp>`, `<ffcl/kmedoids.hpp>`, `<ffcl/search.hpp>`,
`<ffcl/datastruct.hpp>`, `<ffcl/common.hpp>`. Each pulls in its own headers, and nothing from
`benchmark/` or `test/`.

Every algorithm follows the same shape: build an indexer over your samples once, then call the
algorithm. The examples below are complete and compile on their own; each includes only its own
umbrella header.

### KMeans

`Lloyd`, `Hamerly` (the default, and the faster of the two) and k-means++ initialisation.

```cpp
#include <ffcl/kmeans.hpp>
#include <cstddef>
#include <iostream>
#include <vector>

int main() {
    using dType                  = float;
    const std::size_t n_features = 2;
    std::vector<dType> data      = {  // two tight blobs of four, row-major: x0 y0 x1 y1 ...
        0.0f, 0.0f, 0.1f, 0.0f, 0.0f, 0.1f, 0.1f, 0.1f,
        5.0f, 5.0f, 5.1f, 5.0f, 5.0f, 5.1f, 5.1f, 5.1f,
    };
    auto kmeans = ffcl::KMeans<dType>(2);
    kmeans.set_options(ffcl::KMeans<dType>::Options().n_init(10).max_iter(100));

    // k-means++ seeding, then Lloyd iterations
    kmeans.fit<ffcl::Lloyd>(data.begin(), data.end(), n_features);

    const auto labels = kmeans.predict(data.begin(), data.end(), n_features);
    for (std::size_t i = 0; i < labels.size(); ++i) std::cout << i << " -> " << labels[i] << '\n';
}
```

Swap `ffcl::Lloyd` for `ffcl::Hamerly` to use the bound-based variant: same result, fewer distance
computations per iteration.

### KMedoids

`FasterPAM` (the default), `FasterMSC`, and `pam::build` for the initial medoids. Medoids are real
samples rather than means, which makes the result robust to outliers — usually what you want on a
laser scan.

```cpp
#include <ffcl/kmedoids.hpp>
#include <cstddef>
#include <iostream>
#include <vector>

int main() {
    using dType                  = float;
    const std::size_t n_features = 2;
    std::vector<dType> data      = {
        0.0f, 0.0f, 0.1f, 0.0f, 0.0f, 0.1f, 0.1f, 0.1f,
        5.0f, 5.0f, 5.1f, 5.0f, 5.0f, 5.1f, 5.1f, 5.1f,
        9.0f, 0.0f,   // one outlier
    };
    auto kmedoids = ffcl::KMedoids<dType>(2);

    // the medoid indices, one per cluster
    const auto medoids = kmedoids.fit<ffcl::FasterPAM>(data.begin(), data.end(), n_features);
    for (const auto medoid : medoids) std::cout << "medoid " << medoid << '\n';

    const auto labels = kmedoids.predict(data.begin(), data.end(), n_features);
    for (std::size_t i = 0; i < labels.size(); ++i) std::cout << i << " -> " << labels[i] << '\n';
}
```

### Choosing the number of clusters

KMeans and KMedoids need `n_clusters` / `n_medoids` up front. When you do not know it, sweep the
candidate values and keep the one with the highest mean silhouette score — `silhouette()` returns a
per-sample score in `[-1, 1]`, and `get_average_silhouette()` reduces it to one number.

```cpp
#include <ffcl/kmeans.hpp>
#include <ffcl/common/math/heuristics/SilhouetteMethod.hpp>
#include <cstddef>
#include <iostream>
#include <vector>

int main() {
    using dType                  = float;
    const std::size_t n_features = 2;
    std::vector<dType> data      = {
        0.0f, 0.0f, 0.1f, 0.0f, 0.0f, 0.1f, 0.1f, 0.1f,
        5.0f, 5.0f, 5.1f, 5.0f, 5.0f, 5.1f, 5.1f, 5.1f,
        9.0f, 9.0f, 9.1f, 9.0f, 9.0f, 9.1f, 9.1f, 9.1f,
    };

    std::size_t best_k     = 0;
    double      best_score = -2.0;

    for (std::size_t k = 2; k <= 6; ++k) {
        auto kmeans = ffcl::KMeans<dType>(k);
        kmeans.set_options(ffcl::KMeans<dType>::Options().n_init(10));
        kmeans.fit<ffcl::Lloyd>(data.begin(), data.end(), n_features);

        const auto labels = kmeans.predict(data.begin(), data.end(), n_features);

        const auto scores = ffcl::common::math::heuristics::silhouette(
            data.begin(), data.end(), n_features, labels.begin(), labels.end());
        const auto score =
            ffcl::common::math::heuristics::get_average_silhouette(scores.begin(), scores.end());

        std::cout << "k = " << k << "  silhouette " << score << '\n';

        if (score > best_score) {
            best_score = score;
            best_k     = k;
        }
    }
    std::cout << "best k = " << best_k << '\n';
}
```

The same loop works for `ffcl::KMedoids<dType>` with `fit<ffcl::FasterPAM>`. Two caveats: the score is
computed pairwise, so it costs O(n²) and is worth it only on a subsample for large inputs; and it
favours convex, well-separated clusters, which is exactly the shape KMeans and KMedoids produce but
not what DBSCAN or HDBSCAN are for — those need no `k` and should not be tuned this way.

### DBSCAN

Grid-accelerated up to 3 features, tree traversal above that; the dispatch is automatic. `radius` and
`min_samples` are the two knobs. Note that `min_samples` **excludes** the sample itself, unlike
HDBSCAN's `k`.

```cpp
#include <ffcl/dbscan.hpp>
#include <ffcl/datastruct/tree/kdtree/KDTree.hpp>
#include <cstddef>
#include <iostream>
#include <numeric>
#include <vector>

int main() {
    using dType                  = float;
    const std::size_t n_features = 2;
    std::vector<dType> data      = {
        0.0f, 0.0f, 0.1f, 0.0f, 0.0f, 0.1f, 0.1f, 0.1f,
        5.0f, 5.0f, 5.1f, 5.0f, 5.0f, 5.1f, 5.1f, 5.1f,
        20.0f, 20.0f,  // isolated: noise
    };
    const std::size_t n_samples = data.size() / n_features;

    auto indices = std::vector<std::size_t>(n_samples);
    std::iota(indices.begin(), indices.end(), std::size_t{0});

    using IndexerType = ffcl::datastruct::KDTree<std::vector<std::size_t>::iterator,
                                                 std::vector<dType>::iterator>;
    auto indexer = IndexerType(indices.begin(), indices.end(), data.begin(), data.end(), n_features);

    auto dbscan = ffcl::DBSCAN<decltype(indexer)>();
    dbscan.set_options(ffcl::DBSCAN<decltype(indexer)>::Options().radius(1.0f).min_samples(2));

    const auto labels = dbscan.predict(std::move(indexer));
    for (std::size_t i = 0; i < labels.size(); ++i) std::cout << i << " -> " << labels[i] << '\n';
}
```

Label `0` is noise; the two blobs become clusters `1` and `2`.

### HDBSCAN

No radius to choose: it builds a hierarchy and selects clusters by stability. `min_cluster_size` is
the main knob and `k_nearest_neighbors` sets the core distance.

```cpp
#include <ffcl/hdbscan.hpp>
#include <ffcl/datastruct/tree/kdtree/KDTree.hpp>
#include <cstddef>
#include <iostream>
#include <numeric>
#include <vector>

int main() {
    using dType                  = float;
    const std::size_t n_features = 2;
    std::vector<dType> data      = {
        0.0f, 0.0f, 0.1f, 0.0f, 0.0f, 0.1f, 0.1f, 0.1f,
        5.0f, 5.0f, 5.1f, 5.0f, 5.0f, 5.1f, 5.1f, 5.1f,
    };
    const std::size_t n_samples = data.size() / n_features;

    auto indices = std::vector<std::size_t>(n_samples);
    std::iota(indices.begin(), indices.end(), std::size_t{0});

    using IndexerType = ffcl::datastruct::KDTree<std::vector<std::size_t>::iterator,
                                                 std::vector<dType>::iterator>;
    auto indexer = IndexerType(indices.begin(), indices.end(), data.begin(), data.end(), n_features);

    auto hdbscan = ffcl::HDBSCAN<IndexerType>();
    hdbscan.set_options(typename ffcl::HDBSCAN<IndexerType>::Options()
                            .min_cluster_size(4)
                            .k_nearest_neighbors(2));

    const auto labels = hdbscan.predict(std::move(indexer));
    for (std::size_t i = 0; i < labels.size(); ++i) std::cout << i << " -> " << labels[i] << '\n';
}
```

### Minimum spanning tree

`make_tree` is the single-tree Borůvka step, `make_tree_2` the dual-tree one — both over mutual
reachability, both exact. The dual tree is several times faster and is what HDBSCAN uses.

```cpp
#include <ffcl/datastruct/graph/spanning_tree/BoruvkasAlgorithm.hpp>
#include <ffcl/datastruct/tree/kdtree/KDTree.hpp>
#include <cstddef>
#include <iostream>
#include <numeric>
#include <vector>

int main() {
    using dType                  = float;
    const std::size_t n_features = 2;
    std::vector<dType> data      = { 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 1.0f, 5.0f, 5.0f, 6.0f, 5.0f };
    const std::size_t n_samples  = data.size() / n_features;

    auto indices = std::vector<std::size_t>(n_samples);
    std::iota(indices.begin(), indices.end(), std::size_t{0});

    using IndexerType = ffcl::datastruct::KDTree<std::vector<std::size_t>::iterator,
                                                 std::vector<dType>::iterator>;
    auto indexer = IndexerType(indices.begin(), indices.end(), data.begin(), data.end(), n_features);

    auto boruvka = ffcl::BoruvkasAlgorithm<decltype(indexer)>();
    boruvka.set_options(typename ffcl::BoruvkasAlgorithm<decltype(indexer)>::Options()
                            .k_nearest_neighbors(3));

    const auto mst = boruvka.make_tree_2(std::move(indexer));
    for (const auto& [u, v, weight] : mst) std::cout << u << " - " << v << " : " << weight << '\n';
}
```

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
