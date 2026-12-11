# FFCL

**FFCL** is a header-only C++17 clustering library built with robotics in mind, so it is tuned for
the 2- and 3-dimensional data that point clouds, laser scans and localisation pipelines produce; and
it stays correct and fast up to 4 dimensions and beyond.

It is a **competitive** library. On the workloads measured in
[`benchmark_references/README.md`](benchmark_references/README.md) it is among the best of the ten
reference implementations it is compared against: first on full HDBSCAN at every dimension, first or
second on DBSCAN, and within about 1.2x of the fastest library on the minimum spanning tree. It is
behind on raw KD-tree construction and single-threaded k-nearest-neighbour queries, where specialised
header-only trees still win.

Treat those rankings as indicative rather than absolute. **Deciding which clustering library is
"best" is genuinely hard, because the answer depends on the distribution of the data** - density,
dimension, cluster shape, duplicates, and whether the workload is a build, a query or a full
clustering. The tables in [`benchmark/README.md`](benchmark/README.md) (Linux `x86_64`) and
[`benchmark/apple_m3_pro_macos.md`](benchmark/apple_m3_pro_macos.md) (Apple M3 Pro, macOS arm64)
report FFCL alone across seven dataset shapes;
[`benchmark_references/README.md`](benchmark_references/README.md) (Linux `x86_64`) and
[`benchmark_references/apple_m3_pro_macos.md`](benchmark_references/apple_m3_pro_macos.md) (Apple M3
Pro, macOS arm64) report the comparison against reference libraries, with the exact settings, so you
can judge whether your own data resembles any of them.

Everything is templated on **random-access iterators**, so any contiguous 2-D buffer you already hold
is accepted directly: a `std::vector`, a raw `float*` from a sensor or a point-cloud library, an
`Eigen::Matrix`'s `data()`. All an algorithm needs is a `begin`, an `end` and the number of features -
there is no conversion step and your samples are never copied. Any coherent value type works,
integers as well as `float` or `double`. There is nothing to link beyond a C++17 compiler and,
optionally, OpenMP.

It covers the whole path from a spatial index to labels: a KD-tree with pluggable axis-selection and
splitting policies, k-nearest-neighbour and radius search with pruning buffers, DBSCAN, HDBSCAN,
KMeans, KMedoids, a Borůvka minimum spanning tree over mutual reachability, and the silhouette method.
It also covers the step before that: a range image built from a depth or disparity buffer, and the
Bogoslavskyi-Stachniss segmentation that turns one into ground-removed clusters.

## Two branches

| branch | standard | compiler | what differs |
| --- | --- | --- | --- |
| `main` | C++17 | g++ 11 or later | the released line; runs on ROS 2 Humble and Jazzy |
| `ffcl-gcc16` | C++23 | g++ 16 or later | `std::mdspan` sample views, concepts instead of traits, three benchmark extent configurations |

The algorithms, the API shape and the results are the same on both. The C++23 branch is the one to
build when the toolchain allows it; `main` is the one that runs on a current LTS distribution.

A call site moves between them by changing the include. The differences that remain:

| | C++17 (`main`) | C++23 (`ffcl-gcc16`) |
| --- | --- | --- |
| sample views | iterator ranges | `std::mdspan` |
| capability constraints | `is_radius_index_v` and friends | `radius_index` and friends |
| label buffer | `ffcl::common::Span<Label>` | `std::span<Label>` |
| multi-index access | `view(i, j)` via the fallback | `view[i, j]` |
| custom contiguous iterator | rejected by `is_contiguous_iterator_v` | accepted by `std::contiguous_iterator` |

`ffcl::common::Span` converts implicitly from an lvalue container, so `predict(image, labels)` with a
`std::vector` compiles unchanged on both.

## Where things are

```
include/ src/                the library (header-only; src/ holds one translation unit)
test/                        fast functional unit tests, mirroring include/ffcl
benchmark/                   FFCL on its own: measurements, benchmark/README.md (Linux x86_64),
                             and benchmark/apple_m3_pro_macos.md (Apple M3 Pro arm64)
benchmark_references/        the comparison against other libraries: clones, adapters, scripts,
                             benchmark_references/README.md (Linux x86_64), and
                             benchmark_references/apple_m3_pro_macos.md (Apple M3 Pro arm64)
```

`benchmark/` measures FFCL and reports FFCL numbers only; `benchmark_references/` is the only place
another library appears.

## What it provides

| Component | What you get |
| --- | --- |
| KD-tree | `datastruct::KDTree` built over an index range only; the sample buffer is never copied. Axis selection `HighestVarianceBuild` (default), `MaximumSpreadBuild`, `CycleThroughAxesBuild`; splitting `QuickselectMedianRange` (default), `MidpointRange`. Both are policy classes you can replace, and an optional feature mask restricts the axes considered. |
| Search | `search::SingleTreeTraverser` and `search::DualTreeTraverser` over an indexer: k-NN, radius and dual-tree edge queries. A traverser owns the indexer and the tree walk, and validates the queries; the dual-tree one adds the shortest-edge step. The CRTP buffers (`Unsorted`, `WithMemory`, `WithUnionFind`, `EdgesBuffer`) carry the bound and the pruning rule. |
| Indexers | `datastruct::KDTree` models `radius_index` and `knn_index`; `datastruct::GridIndexer` models `radius_index`. An algorithm constrains on the capability it needs, so a new indexer needs no algorithm rewritten. |
| DBSCAN | `DBSCAN<Indexer>` dispatches at compile time to `TreeDBSCAN` or `GridDBSCAN`; `DBSCAN<>` erases the index type and picks one at run time from the feature count and thread count. |
| HDBSCAN | `HDBSCAN<Indexer, Traverser>`: Borůvka MST over mutual reachability → single linkage tree → condensed tree → flat labels. |
| KMeans | `Lloyd`, `Hamerly` (default), k-means++ initialisation. |
| KMedoids | `FasterPAM` (default), `FasterMSC`, `pam::build` initialisation. |
| MST | `BoruvkasAlgorithm<Traverser>`: `make_tree` (single-tree) and `make_tree_2` (dual-tree, dual traversers only), the strategy being the traverser. |
| Range images | `SensorGeometry` (uniform or per-row elevation), `PinholeGeometry`, `RangeImage` with `RangeImageView` and `RangeMaskView`, `PixelStencil`, `PixelNeighbourhood`. |
| Segmentation | `RangeSegmentation`: the Bogoslavskyi-Stachniss ground removal and connected-component labelling, four `predict` overloads. |
| Silhouette | Per-sample scores and their mean, for choosing k. |
| Containers and bounds | `UnionFind`, `ConcurrentUnionFind`, `FeaturesVector`, `FeaturesMask`, `PairwiseDistanceMatrix`, `SmallVector`, `SparseGrid`; `AABB`, `AABBWithCentroid`, `Ball`, `UnboundedBall`. |

**Breaking:** `search::Searcher` and `search::TreeTraverser` are removed. Both were layers over the same
indexer: `Searcher` forwarded to `TreeTraverser`, which held the walks but only reached them through a
traverser that already owned it. There are two types now, and they are the whole search layer:

- `search::SingleTreeTraverser<Indexer>` owns the indexer and the single-tree descent.
- `search::DualTreeTraverser<Indexer>` derives from it and adds the dual descent and
  `dtt_shortest_edge`.

An algorithm that searches a tree takes one of them and constrains on `is_traverser_v` (C++17) or
`traverser` (C++23); one that needs the shortest-edge step constrains on `is_dual_traverser_v` /
`dual_traverser`. `DualTreeTraverser::dtt_shortest_edge` no longer takes a query indexer alongside the
query nodes: the per-subtree form takes the nodes and the buffer, and the query tree is the one the
traverser owns.

## Architecture

```mermaid
flowchart TB
    subgraph ALGO["ffcl - clustering algorithms"]
        DB["DBSCAN"]
        HDB["HDBSCAN"]
        KM["KMeans"]
        KMD["KMedoids"]
        SEG["RangeSegmentation"]
    end

    subgraph SEARCH["ffcl::search - traversers and buffers"]
        SEA["SingleTreeTraverser<br/>DualTreeTraverser"]
        BUF["buffers<br/>Unsorted · WithMemory<br/>WithUnionFind · EdgesBuffer"]
    end

    subgraph DATA["ffcl::datastruct - indexers and containers"]
        IDX["indexers<br/>KDTree · GridIndexer<br/>SparseGrid"]
        POL["policies<br/>axis selection · splitting rule"]
        BND["bounds<br/>AABB · Ball · UnboundedBall"]
        GR["MST · Boruvka<br/>CoreDistances"]
        CT["SingleLinkage / Condensed<br/>cluster trees"]
        CNT["UnionFind · FeaturesVector<br/>PairwiseDistanceMatrix"]
        RI["range images<br/>RangeImage · PixelStencil<br/>SensorGeometry · PinholeGeometry"]
    end

    subgraph COMMON["ffcl::common - utilities"]
        MATH["math/<br/>distances · statistics · sorting<br/>sampling · silhouette"]
        UTIL["Utils · Timer · Parallel"]
    end

    ALGO --> SEARCH
    ALGO --> DATA
    SEARCH --> DATA
    DATA --> COMMON
    HDB --> GR
    HDB --> CT
    SEG --> RI
    SEA -.-> BUF
    IDX -.-> POL
    IDX -.-> BND
```

- **`common`** - distances, statistics, sorting, sampling, silhouette, `Timer`, OpenMP helpers.
- **`datastruct`** - the indexers (a KD-tree and a sparse grid, both `radius_index`; the tree is also
  `knn_index`), their policies and bounds, spanning trees, cluster trees, containers, and the range
  image views.
- **`search`** - the traversals and the buffers that decide which nodes a query visits.
- **`ffcl`** - the clustering algorithms, each a thin layer over a traverser, and the segmentation,
  which is a layer over a range image.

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
cmake -B build -DCMAKE_BUILD_TYPE=Release . && cmake --build build -j
# the unit tests -> test/build/
cmake -B test/build -DMODE=gtest -DCMAKE_BUILD_TYPE=Release . && cmake --build test/build -j
ctest --test-dir test/build
# the FFCL benchmark, with OpenMP for the threaded rows -> benchmark/build/
cmake -B benchmark/build -DMODE=benchmark -DCMAKE_BUILD_TYPE=Release -DTHREADS_ENABLED=true . \
  && cmake --build benchmark/build -j
# the reference suite -> benchmark_references/build/
cmake -S benchmark_references -B benchmark_references/build
cmake --build benchmark_references/build -j
# Debug, Release, RelWithDebInfo and MinSizeRel, with a flag check per type -> build-check-<type>/
./scripts/check-build-types.sh
```

Options: `-DTHREADS_ENABLED=true` parallelises the independent loops with OpenMP, `-DVERBOSE=true`
prints the per-stage timings, `-DFFCL_NATIVE_ARCH=ON` adds `-march=native`,
`-DFFCL_VALIDATE_INPUT=OFF` skips the non-finite and integral-overflow checks (see
[Non-finite input](#non-finite-input)) and `-DFFCL_SANITIZE=address,undefined` builds with the
sanitizers (see [Sanitizers](#sanitizers)). Benchmark datasets are generated, not versioned, one
directory per (samples, features) cell:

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
g++ -std=c++17 -O3 -Iffcl/include my_program.cpp
```

`-Iffcl/include` is the whole integration. `src/ffcl.cpp` only gives the shared-library target a
translation unit and a version symbol; a consumer of the headers never compiles or links it. Add
`-fopenmp -DTHREADS_ENABLED=true` for the OpenMP loops; without them every helper is sequential.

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
samples rather than means, which makes the result robust to outliers; usually what you want on a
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

`predict` assigns every input sample to the nearest fitted medoid. The fitted medoids are sample
indices, so on new data of the same shape it reads the sample at each stored medoid position; pass the
fitted data itself when you want the training assignment.

### Choosing the number of clusters

KMeans and KMedoids need `n_clusters` / `n_medoids` up front. When you do not know it, sweep the
candidate values and keep the one with the highest mean silhouette score - `silhouette()` returns a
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
not what DBSCAN or HDBSCAN are for; those need no `k` and should not be tuned this way.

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

`make_tree` is the single-tree Borůvka step, `make_tree_2` the dual-tree one; both over mutual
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

    // The traverser is the strategy: DualTreeTraverser (the default) or SingleTreeTraverser.
    using TraverserType = ffcl::search::DualTreeTraverser<IndexerType>;
    auto boruvka        = ffcl::BoruvkasAlgorithm<TraverserType>();
    boruvka.set_options(typename ffcl::BoruvkasAlgorithm<TraverserType>::Options().k_nearest_neighbors(3));

    const auto mst = boruvka.make_tree_2(std::move(indexer));
    for (const auto& [u, v, weight] : mst) std::cout << u << " - " << v << " : " << weight << '\n';
}
```

### Range images and segmentation

A range image is a 2-D view over a depth or disparity buffer. `RangeImageView` adapts a buffer you
already hold; `SensorGeometry` turns a row index into an elevation angle, either uniform or from a
per-row table, and `PinholeGeometry` does the same for a camera. `RangeSegmentation` then applies the
Bogoslavskyi-Stachniss rule: two neighbouring pixels belong to the same object when the angle between
their rays is below a threshold that grows with range, and the connected components of that relation
are the clusters.

```cpp
#include <ffcl/range_segmentation.hpp>
#include <cstdint>
#include <iostream>
#include <vector>

int main() {
    const std::size_t n_rows = 3, n_columns = 4;
    // Quantized millimetres, row-major, 0 meaning "no measurement".
    std::vector<std::uint16_t> depth = { 1000, 1000, 1000, 1000,
                                         1000, 1000, 1000, 1000,
                                         1000, 1000, 1000, 1000 };

    // A uniform grid: 15 degrees of vertical field of view, 1 degree between rows and columns.
    auto geometry = ffcl::datastruct::SensorGeometry(15.0, 90.0, 1.0);
    auto image    = ffcl::datastruct::make_range_image_view(depth.begin(), depth.end(), n_columns, 0.001);

    // The label type is the third parameter; the geometry is the fourth and defaults to SensorGeometry.
    using SegmentationType = ffcl::RangeSegmentation<std::uint16_t, std::size_t, std::uint32_t>;
    auto segmentation      = SegmentationType(
        geometry, SegmentationType::Options().angle_threshold(45.0 * ffcl::datastruct::kPi / 180.0));

    std::vector<std::uint32_t> labels(depth.size());
    const auto n_clusters = segmentation.predict(image, labels);
    std::cout << n_clusters << " clusters\n";
}
```

The four `predict` overloads cover a full frame, a masked frame, a caller-owned label buffer and a
caller-owned buffer plus mask. A value of 0 in the buffer is "no measurement" and never joins a
cluster; NaN and infinities are treated the same way. The segmentation is a single pass over the
image plus a union-find, so it is linear in the pixel count.

## Where the results are

- [`benchmark/README.md`](benchmark/README.md) - FFCL's own numbers on the generated 2-D datasets.
- [`benchmark/apple_m3_pro_macos.md`](benchmark/apple_m3_pro_macos.md) - standalone FFCL numbers on Apple M3 Pro (macOS arm64).
- [`benchmark_references/README.md`](benchmark_references/README.md) - the multi-dimension matrix
  against the other libraries FFCL is compared with.
- [`benchmark_references/apple_m3_pro_macos.md`](benchmark_references/apple_m3_pro_macos.md) - reference comparison matrix on Apple M3 Pro (macOS arm64).

Each file is regenerated from the raw JSON by the script next to it, so it records the machine and
the exact settings of the run it describes.

## Accuracy and precision

FFCL is templated on the value type and defaults to `float`. There is **no tolerance and no precision
guarantee**: every comparison is exact in the type you instantiate, and nothing more.

- Distances are computed in the feature type. For `float` features a squared Euclidean distance is a
  `float` sum (folded with `std::fma` for one to four features); for `double` features it is a `double`
  sum.
- DBSCAN's core test is `squared_distance < radius * radius`. The radius is squared in `double`, where
  a `float` radius and a `float` squared distance are both exact, so the test agrees with
  `distance < radius` - but a sample whose true distance is `eps ± 1 ulp` can still land on either
  side of it.
- HDBSCAN's core distance is the k-th neighbour distance from the same kernel. A sample near the
  core-distance boundary changes the mutual-reachability weights of its edges and can change the whole
  hierarchy.

What that means in practice:

- A point at `eps ± 1 ulp` may be core, border or noise depending on rounding. The same holds at the
  core-distance boundary in HDBSCAN.
- `float` and `double` can produce *different partitions* on the same data, not merely different
  distances. So can a compiler or flag change, because the summation order is not fixed across builds.
- Nothing here is guaranteed to be bit-reproducible across builds or architectures.

Practical advice: when the epsilon margin is thin; points deliberately placed near the boundary, or
`eps` chosen from a k-distance plot where the knee is flat; use `double`. When the clusters are well
separated relative to `eps`, `float` is fine and halves the memory traffic.

## Non-finite input

Depth images, stereo disparity maps and some lidar drivers produce NaN at invalid pixels and infinite
coordinates at saturated ones. FFCL does **not** treat those as data: **filtering non-finite samples is
the caller's responsibility.** With `FFCL_VALIDATE_INPUT` on (the default) every entry point checks the
samples and the query points and throws `std::invalid_argument` with a message that names the contract:

```cpp
// a depth frame with invalid pixels: drop them first
std::vector<float> filtered;
for (std::size_t i = 0; i < points.size(); i += n_features) {
    bool finite = true;
    for (std::size_t f = 0; f < n_features; ++f) finite = finite && std::isfinite(points[i + f]);
    if (finite) filtered.insert(filtered.end(), points.begin() + i, points.begin() + i + n_features);
}
```

The check reads the exponent bits rather than calling `std::isfinite`, so it keeps working under
`-ffast-math`. It costs one pass over the sample array per fit (`O(n · d)`) and one pass over the query
point per query (`O(d)`). `-DFFCL_VALIDATE_INPUT=OFF` compiles it away; non-finite input is then a
caller precondition whose result is unspecified, and the Borůvka iteration bound is the only remaining
safety net. The measured cost at n = 10 000, 2-D, one thread, over 15 runs, is +1.2% on the tree build,
+0.8% on a KMeans fit, +0.5% on DBSCAN and below the noise floor on k-NN, radius search, HDBSCAN and
KMedoids. The per-query check does not show up in the k-NN or radius rows at all.

Integral features have the same switch around a second constructor check: the squared Manhattan
diameter of the samples' bounding box has to fit in the feature type, otherwise a distance would
overflow. It is one `O(d)` pass over the root box, not a check inside the distance loop, and it measures
as free (within run-to-run noise) on a 10 000-sample `int` tree. With the switch off, that bound is the
caller's precondition too.

The alternative; letting a NaN through; is worse than an exception: with a NaN coordinate the Borůvka
loop never merges a component and HDBSCAN does not terminate.

## Sanitizers

`-DFFCL_SANITIZE=address,undefined` adds `-fsanitize=address,undefined -fno-omit-frame-pointer
-fno-sanitize-recover=all -g` to the library, the tests and the benchmark. `-fno-sanitize-recover=all`
turns a UBSan report into an abort, so a finding fails a test instead of scrolling past in the log.

```sh
cmake -B test/build-asan -DMODE=gtest -DCMAKE_BUILD_TYPE=Release -DFFCL_SANITIZE=address,undefined .
cmake --build test/build-asan -j
ASAN_OPTIONS=detect_leaks=1 ctest --test-dir test/build-asan --output-on-failure
```

Run on 2026-12-07 with g++ 11.4, g++ 16.0 and clang 21.1 (ASan, UBSan and LeakSanitizer): all 61
test targets pass clean, and so does a benchmark smoke path (every algorithm at n = 1 000, 2-D, one and
six threads). Two defects were found and fixed, neither suppressed:

| finding | where | fix |
| --- | --- | --- |
| LeakSanitizer: 10 752 bytes leaked, one block per query | `SmallVector` | the destructor called `clear()`, which only resets the size, so a vector that had spilled to the heap never freed its block. The destructor and the move assignment now release it. Every DBSCAN query with more than 16 neighbours leaked before this. |
| AddressSanitizer: heap-buffer-overflow, 4-byte read past a 12-byte allocation | `translate_right_range_to_origin` | the feature count was taken from the right range, so the subtraction read past the end of the origin as soon as the right range held more than one sample. The origin is now indexed modulo its own length. |

No false positives needed suppressing. The `-fno-sanitize-recover=all` flag is what makes the run
meaningful: without it UBSan prints and continues.

## Fuzzing

`fuzz/FuzzClustering.cpp` is a libFuzzer target over the clustering entry points. It is opt-in and
clang-only, so a normal build never pays for it:

```sh
cmake -B fuzz/build -DFFCL_FUZZ=ON -DCMAKE_CXX_COMPILER=clang++ .
cmake --build fuzz/build -j
./fuzz/build/ffcl_fuzz_clustering -max_total_time=300 fuzz/corpus fuzz/seeds
```

The input is a small structured record rather than raw bytes; sample count, feature count,
coordinates with reserved values for NaN and ±Inf, `eps`, `min_samples`, `k` - so the degenerate cases
are reached on purpose. It asserts only the invariants that must hold for any accepted input: a label
per sample, every label in range, at most `n` clusters, and the DBSCAN connectivity guarantee that two
core points within `eps` of each other carry the same label. `fuzz/seeds` holds ten hand-written seeds;
`fuzz/corpus` is where a run accumulates coverage and is gitignored.

A seven-minute run (1 732 374 executions, 989 corpus entries, `-timeout=15`) found no crash, no hang
and no invariant violation. The bugs the fuzzer would have caught; the empty-input `KMeans` segfault
and the `HDBSCAN` hang on NaN; were found first by the degenerate-input tests and are fixed.

## Compiler flags and deployment

Release builds use `-O3`, not `-Ofast`, and do **not** pass `-march=native` unless you ask.

**`-Ofast` is wrong for this library.** It implies `-ffinite-math-only`, under which the compiler may
assume that no value is NaN or infinite. `std::isnan()` and `std::isfinite()` are then folded to a
constant and every NaN check in your code silently stops working. The library's own check reads the
exponent bits, so it still rejects a non-finite value that reaches it in memory, but the distance
arithmetic itself may already have been optimised on the assumption that the value cannot occur. The
regression test is `DistancesTest.NaNPropagatesThroughTheSquaredEuclideanDistance`: it passes under
`-O3` and fails under `-Ofast`. `-O3` keeps IEEE semantics.

**`-march=native` is a deployment decision, not a default.** A binary built with it on a desktop does
not run on a different or older CPU; a Jetson, a Graviton, a field laptop; and the failure is
`SIGILL` at start-up, not a slow path. It is behind `-DFFCL_NATIVE_ARCH=ON` (default `OFF`). Turn it on
when you build on the target or for the target's exact `-march`.

### What the flags cost

Measured on the 2-D, n = 10 000 rows of [`benchmark/README.md`](benchmark/README.md), single-threaded,
median of three whole runs, geometric mean over the seven datasets, in ms. `-O3 + native` isolates the
`-Ofast` change; the last column is the new default against the old one.

| row | `-Ofast -march=native` | `-O3 -march=native` | `-O3` (default) | default / old |
| --- | --- | --- | --- | --- |
| build | 0.739 | 0.638 | 0.684 | **0.93** |
| knn | 0.347 | 0.341 | 0.369 | 1.06 |
| radius | 0.944 | 0.957 | 1.036 | 1.10 |
| dbscan | 1.639 | 1.650 | 1.902 | 1.16 |
| mst k=2 | 15.361 | 15.874 | 16.716 | 1.09 |
| mst k=5 | 16.375 | 16.835 | 17.425 | 1.06 |
| mst k=10 | 15.343 | 15.256 | 16.053 | 1.05 |
| mst_single k=2 (n = 5 000) | 17.839 | 18.595 | 21.355 | 1.20 |
| dendrogram k=2 | 16.162 | 16.637 | 17.464 | 1.08 |
| condensed k=2 | 15.960 | 16.467 | 17.334 | 1.09 |
| hdbscan k=2 | 16.116 | 16.550 | 17.381 | 1.08 |
| hdbscan k=10 | 16.198 | 16.262 | 17.121 | 1.06 |
| kmeans | 2.906 | 3.618 | 4.438 | **1.53** |
| kmedoids (n = 5 000) | 175.901 | 177.169 | 177.390 | 1.01 |

**The cost is material and it is not uniform.** The HDBSCAN family pays 4 to 9%, DBSCAN 16%, the
single-tree MST 20%, radius search 10% and kNN 6%. Tree construction is 7% *faster*. KMeans is the
outlier at **53% slower**: `-Ofast` lets the compiler reassociate and vectorise the distance and
centroid reductions, which `-O3` may not do because it has to preserve IEEE rounding. Most of the
KMeans gap is the `-Ofast` half (25%), the rest is `-march=native` (23%). If KMeans throughput matters
more to you than NaN semantics, `-DFFCL_OPTIMIZATION_FLAGS=-Ofast` still builds with it; but then
filter non-finite samples yourself: the bit-level check survives, yet the arithmetic around it no
longer has to preserve NaN semantics.

The six-thread rows were measured too. They are dominated by scheduling noise (±10% between identical
runs), so only KMeans (+34%) and the single-tree MST (+15%) show a consistent regression; the rest are
within noise.

On a robot: build with the defaults, or cross-compile for the target's exact `-march`. Do not ship a
`-march=native` binary off the machine that built it.

## ROS 2 and deployment

`RelWithDebInfo` is the build type to ship, and the one a colcon workspace uses. It takes `-O2 -g` from
CMake's per-configuration flags and the standard, the warning set and `-fopenmp` from this project's
`CMakeLists.txt`. The flags below are the deployment hardening on top of that; what the optimisation
level itself costs is in [What the flags cost](#what-the-flags-cost), and the NaN semantics behind the
choice of `-O3` in [Compiler flags and deployment](#compiler-flags-and-deployment).

A plain CMake package in a colcon workspace needs a `package.xml` with `<build_type>cmake</build_type>`.
`--packages-select` keeps the flags off the other packages, because `CMAKE_CXX_FLAGS` reaches every
target of the package it is passed to:

```sh
colcon build --packages-select ffcl --cmake-args \
  -DCMAKE_BUILD_TYPE=RelWithDebInfo \
  -DCMAKE_CXX_FLAGS="-D_GLIBCXX_ASSERTIONS -fstack-protector-strong -fPIE -ffp-contract=off" \
  -DCMAKE_EXE_LINKER_FLAGS="-pie -Wl,-z,relro,-z,now" \
  -DCMAKE_SHARED_LINKER_FLAGS="-Wl,-z,relro,-z,now"
```

| flag | what it does |
| --- | --- |
| `-D_GLIBCXX_ASSERTIONS` | bounds and precondition checks in libstdc++ containers and views |
| `-fstack-protector-strong` | stack canary on every function with an array or an address-taken local |
| `-fPIE -pie` | position-independent executable, so ASLR applies to the node |
| `-Wl,-z,relro,-z,now` | full RELRO: the GOT is read-only after relocation |
| `-ffp-contract=off` | no FMA contraction, so a result does not change between x86-64 and aarch64; a last-bit difference flips a sample in or out at the `eps` boundary |

**Build for the target, not the build host.** `-march=native` is for building **on** the target only; a
binary built with it on a desktop dies with `SIGILL` on a different CPU. Name the target instead:

| target | flag |
| --- | --- |
| Jetson Orin (aarch64) | `-mcpu=cortex-a78ae` |
| Jetson Xavier (aarch64) | `-mcpu=carmel` |
| x86-64, target unknown | `-march=x86-64-v2` |
| x86-64, AVX2 known | `-march=x86-64-v3` |

On aarch64 the flag is `-mcpu`, not `-march`. `x86-64-v2` is the safe floor for anything from the last
decade; `x86-64-v3` adds AVX2 and FMA and is what the library's distance loops vectorise best with.

**`-fno-exceptions` is not compatible.** The library throws `std::invalid_argument` on non-finite input
and on `n_medoids > n_samples`, so a build with exceptions off does not compile; the `throw` in the
validation is rejected. `-fno-rtti` is fine: nothing in the headers uses `typeid` or `dynamic_cast`.

**OpenMP oversubscribes inside a `MultiThreadedExecutor`.** Each parallel region starts its own team of
`omp_get_max_threads()` threads, on top of the executor's. Leave `THREADS_ENABLED` at its default
`OFF` in a node that already runs several callbacks at once. If the loops are worth it, bound the team and pin it:

```sh
OMP_NUM_THREADS=2 OMP_PROC_BIND=true OMP_PLACES=cores
```

Without `OMP_PROC_BIND` and `OMP_PLACES` the threads migrate between cores and the spin barrier at the
end of each parallel region costs about 6 ms; the same order as the region's own work.

**`THREADS_ENABLED` propagates through the target.** The `ffcl` target exports its usage requirements
PUBLIC: the `include/` directory, C++17, OpenMP, `THREADS_ENABLED`, `VERBOSE` and
`FFCL_VALIDATE_INPUT`. A consumer that links `ffcl` (with `add_subdirectory` or FetchContent) gets the
same switches the library was configured with; there is no install/export package yet, so a consumer
that copies headers has to define them itself.

**Sanitizers belong in CI, not in a deployment build.** `-DFFCL_SANITIZE=address,undefined` is a
debugging configuration (see [Sanitizers](#sanitizers)); it costs run time and memory and is not what a
robot should run.

**`_GLIBCXX_ASSERTIONS` is process-wide.** It changes inline code in the libstdc++ headers, so every
translation unit in the process has to agree. Do not enable it in your package while linking a prebuilt
dependency that was compiled without it; the two then see different definitions of the same inline
functions.

## Limitations and TODO

- **No approximate mode.** There is no approximate k-NN and no neighbour-count cap, so there is no
  accuracy-for-speed trade to make: every query is exact. On a dense cloud that is the whole cost.
- **No outlier scores or soft membership.** There is no GLOSH and no HDBSCAN membership probability;
  a sample is either in a cluster or noise. Both would be useful for rejecting noise and weighting
  detections.
- **No tracking over time.** Nothing is incremental or streaming: no cluster-ID persistence, no
  frame-to-frame association, and the tree is not reused between frames. Every frame is clustered from
  scratch.
- **OpenMP only.** There is no way to plug in an existing executor or thread pool (a ROS 2 callback
  group, a TBB arena). Inside an already multi-threaded node the OpenMP team oversubscribes the cores.
- **No timing guarantees.** No worst-case runtime, no time budget, no early cancellation. Dense or
  degenerate clouds; a wall, a ground plane; blow up DBSCAN's neighbour counts and the run time with
  them. Approximate nearest-neighbour search would be the fix and is not implemented.
- **No memory reuse between frames.** The tree, the buffers and the label vectors are allocated per
  call, which hurts the worst-case latency more than the average.
- **Not benchmarked at robotics sizes.** Everything published is n = 10 000. A lidar sweep or a
  downsampled stereo cloud is 50 000 to 500 000 samples.
- **No embedded or server aarch64 numbers and no explicit NEON tuning.** Desktop arm64 numbers on
  Apple M3 Pro (macOS) are in [`benchmark/apple_m3_pro_macos.md`](benchmark/apple_m3_pro_macos.md)
  and [`benchmark_references/apple_m3_pro_macos.md`](benchmark_references/apple_m3_pro_macos.md),
  while Jetson and Graviton remain unmeasured and distance loops rely on compiler auto vectorisation
  instead of hand written NEON.
- **No `install()` / `export()` / `find_package` support.** Only `add_subdirectory` and FetchContent
  consumers inherit the target's include path and flags; an installed copy needs its own package config.
- **No CI script in the repository.** The compiler/build-type matrix is run by hand, so a warning or a
  test failure on one compiler can come back unnoticed.
- **KMeans ranks restarts by the sum of unsquared distances**, not by inertia (the sum of squared
  distances) as scikit-learn does. The choice is deliberate but differs from the usual convention.
- **`pam::` and `kmeans::utils` sit outside `ffcl::`**, in the global namespace. Moving them would break
  the API.
- **Linux aarch64 is untested.** So are clang older than 21, g++ 12 to 14 on this branch, and
  Windows. The benchmark numbers in this README (and the Apple M3 Pro snapshots) predate the audit
  fixes.
- **`RangeSegmentation` allocates two small vectors per frame**, one entry per connected component.
  Cached across frames, not yet removed.

## Requirements and caveats

- **C++17**, no dependencies other than the vendored `rapidjson` used for tree serialization.
- **`<mdspan>`** is not needed on this branch: `common/Mdspan.hpp` provides a fallback and the range
  image views use it. The C++23 branch uses the standard library's when it has one.
- **OpenMP** is linked by the CMake target; the headers only use it with `-DTHREADS_ENABLED=true`.
- Release builds use `-O3` and keep IEEE floating-point semantics. `-DFFCL_NATIVE_ARCH=ON` adds
  `-march=native`; see [Compiler flags and deployment](#compiler-flags-and-deployment).
- **Non-finite samples are rejected**, not clustered. See [Non-finite input](#non-finite-input).
- **`k` counts the sample itself.** `k_nearest_neighbors(2)` is the distance to the nearest *other*
  sample; `k = 1` gives all-zero core distances. DBSCAN's `min_samples` is the opposite convention:
  it counts the *other* samples in the radius, because the query buffer already contains the sample.
- **The ranking metric follows the feature type.** Floating-point features are ranked by squared
  Euclidean distance, integral features by squared Manhattan distance. An integral tree requires the
  squared Manhattan diameter of the samples to fit in the feature type; with `FFCL_VALIDATE_INPUT` on
  the constructor checks it once and throws `std::invalid_argument` otherwise. Large `int` coordinates
  need `int64_t` features or floating point.
- **`FFCL_VALIDATE_INPUT`** (ON by default) controls the non-finite sample/query checks and the integral
  distance-bound check. Turn it off only when the caller guarantees finite input and in-range integral
  coordinates; see [Non-finite input](#non-finite-input).
- `predict` takes the indexer by rvalue reference and consumes it.
