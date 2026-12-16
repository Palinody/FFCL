# FFCL

**FFCL** is a header-only C++17 clustering library built with robotics in mind, so it is tuned for
the 2- and 3-dimensional data that point clouds, laser scans and localisation pipelines produce; and
it stays correct and fast up to 4 dimensions and beyond.

It is a **competitive** library. On the workloads measured in
[`benchmark_references/README.md`](benchmark_references/README.md), against the eight reference
libraries in its tables, it is the fastest in 67 of 140 comparable cells, with a median rank of 2. It
is first on DBSCAN in 8 of 10 cells, and first on the condensed tree, the last HDBSCAN stage a
reference completes, at 1 to 3 dimensions; no reference completes the full HDBSCAN pipeline, so that
row has FFCL alone. It is behind on raw KD-tree construction and on single-threaded k-nearest-neighbour
and radius queries, where specialised header-only trees still win, on the six-thread minimum spanning
tree at 1 to 4 dimensions, where ArborX is up to 1.5x faster, and at 10 dimensions, where `clustering`
builds the minimum spanning tree and the condensed tree 3 to 4x faster.

Treat those rankings as indicative rather than absolute. **Deciding which clustering library is
"best" is genuinely hard, because the answer depends on the distribution of the data** - density,
dimension, cluster shape, duplicates, and whether the workload is a build, a query or a full
clustering. The tables in [`benchmark/README.md`](benchmark/README.md) report FFCL alone across seven
dataset shapes; [`benchmark_references/README.md`](benchmark_references/README.md) reports the
side-by-side comparison, with the exact settings, so you can judge whether your own data resembles
any of them.

Everything is templated on **random-access iterators**, so any contiguous 2-D buffer you already hold
is accepted directly: a `std::vector`, a raw `float*` from a sensor or a point-cloud library, an
`Eigen::Matrix`'s `data()`. All an algorithm needs is a `begin`, an `end` and the number of features -
there is no conversion step and your samples are never copied. The value type is `float` or `double`,
or an integral type for the KD-tree, the searches, DBSCAN (on the tree; the grid takes floating point
only), KMeans, KMedoids with `FasterPAM`, the silhouette (whose scores are then `double`), the
single-tree MST and HDBSCAN with `SingleTreeTraverser`; the dual-tree MST (HDBSCAN's default) and
`FasterMSC` need floating point, and `long double` is rejected at compile time. There is nothing to link
beyond a C++17 compiler and, optionally, OpenMP.

It covers the whole path from a spatial index to labels: a KD-tree with pluggable axis-selection and
splitting policies, k-nearest-neighbour and radius search with pruning buffers, DBSCAN, HDBSCAN,
KMeans, KMedoids, a Borůvka minimum spanning tree over mutual reachability, and the silhouette method.
It also covers the step before that: a range image built from a depth or disparity buffer, and the
Bogoslavskyi-Stachniss segmentation that turns one into clusters. Ground removal is not part of it:
remove the ground first, or filter it out with a class mask.

## Two branches

| branch | standard | compiler | what differs |
| --- | --- | --- | --- |
| `main` | C++17 | g++ 11 or later, clang 21 | the released line; built for ROS 2 Humble (g++ 11, tested) and Jazzy (g++ 13, untested) |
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
                             include/ffcl/third_party/ holds the vendored rapidjson
test/                        fast functional unit tests, mirroring include/ffcl
benchmark/                   FFCL on its own: measurements, tables in benchmark/README.md
benchmark_references/        the comparison against other libraries: clones, adapters, scripts
                             and the tables in benchmark_references/README.md
scripts/                     check-build-types.sh and check-install.sh
cmake/ ci/ .github/          the CMake package template, the CI toolchain script, the workflow
```

`benchmark/` measures FFCL and reports FFCL numbers only; `benchmark_references/` is the only place
another library appears.

## What it provides

| Component | What you get |
| --- | --- |
| KD-tree | `datastruct::KDTree` built over an index range only; the sample buffer is never copied. Axis selection `HighestVarianceBuild` (default), `MaximumSpreadBuild`, `CycleThroughAxesBuild`; splitting `QuickselectMedianRange` (default), `MidpointRange`. Both are policy classes you can replace, and an optional feature mask restricts the axes considered. |
| Search | `search::SingleTreeTraverser` and `search::DualTreeTraverser` over an indexer: k-NN, radius and dual-tree edge queries. A traverser owns the indexer and the tree walk, and validates the queries; the dual-tree one adds the shortest-edge step. The CRTP buffers (`Unsorted`, `WithMemory`, `WithUnionFind`, derived from `StaticBuffer`) and the dual-tree `EdgesBuffer` carry the bound and the pruning rule. |
| Indexers | `datastruct::KDTree` models `radius_index` and `knn_index`; `datastruct::GridIndexer` models `radius_index`. An algorithm constrains on the capability it needs, so a new indexer needs no algorithm rewritten. |
| DBSCAN | `DBSCAN<Indexer>` dispatches at compile time to `TreeDBSCAN` or `GridDBSCAN`; given a tree over the whole dataset it still clusters on a grid when the grid applies. `DBSCAN<>` erases the index type and picks one at run time from the feature type, the feature count and the radius. The thread count picks the algorithm inside `TreeDBSCAN`: the frontier expansion on one thread, three parallel phases on more. |
| HDBSCAN | `HDBSCAN<Indexer, Traverser>`: Borůvka MST over mutual reachability → single linkage tree → condensed tree → flat labels, over a tree that indexes every sample. |
| KMeans | `Lloyd`, `Hamerly` (default), k-means++ initialisation. |
| KMedoids | `FasterPAM` (default), `FasterMSC`; random initial medoids with `n_init` restarts by default, or your own, for example from `ffcl::pam::build`. |
| MST | `BoruvkasAlgorithm<Traverser>`: `make_tree` (single-tree) and `make_tree_2` (dual-tree, dual traversers only), the strategy being the traverser. |
| Range images | `SensorGeometry` (uniform or per-row elevation), `PinholeGeometry`, `RangeImageView` and `RangeMaskView` (in `RangeImage.hpp`), `PixelStencil`, `PixelNeighbourhood`. |
| Segmentation | `RangeSegmentation`: the Bogoslavskyi-Stachniss angle criterion and connected-component labelling, four `predict` overloads. No ground removal: objects standing on the ground connect through it unless it is removed or masked out first. |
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

**Breaking:** `pam::` and `kmeans::utils` moved into `ffcl::`. The PAM BUILD initialisation is
`ffcl::pam::build`, its helpers are `ffcl::pam::utils`, and the k-means helpers are
`ffcl::kmeans::utils`; the old global spellings are gone. Everything the library exposes now lives
under `ffcl::`, so a `using namespace ffcl;` no longer collides with another library's `pam` or
`kmeans` namespace.

**Breaking:** a KMeans algorithm passed to `fit<Algorithm>` is ranked on `inertia()` now, so a custom
algorithm has to provide it next to `total_deviation()`.

`WithMemory` is the buffer that skips the samples of a visited set. It is built from a query (or a
bound) followed by a capacity, a visited set, or a pair of iterators over visited indices. A capacity is
any integral value and keeps the default `std::unordered_set<std::size_t>`; a visited set of any type is
read where it is when passed as an lvalue and moved into the buffer as an rvalue; a pair of iterators
fills a default set that the buffer owns. A buffer that owns its set reads its own copy after a copy or a
move, which the traversers do to every buffer they take.

## Architecture

```mermaid
flowchart TB
    subgraph ALGO["ffcl - clustering algorithms"]
        DB["DBSCAN<br/>TreeDBSCAN · GridDBSCAN"]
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
        KDT["KDTree"]
        GRID["GridIndexer<br/>SparseGrid · CellAdjacency"]
        POL["policies<br/>axis selection · splitting rule"]
        BND["bounds<br/>AABB · Ball · UnboundedBall"]
        GR["BoruvkasAlgorithm · CoreDistances<br/>MinimumSpanningTree"]
        CT["SingleLinkage / Condensed<br/>cluster trees"]
        CNT["UnionFind · ConcurrentUnionFind<br/>SmallVector · PairwiseDistanceMatrix"]
        RI["range images<br/>RangeImageView · PixelStencil<br/>SensorGeometry · PinholeGeometry"]
    end

    subgraph COMMON["ffcl::common - utilities"]
        MATH["math/<br/>distances · statistics<br/>sampling · silhouette"]
        UTIL["Utils · Timer · Parallel · Span<br/>algorithms/: sorting · restarts"]
    end

    DB --> KDT
    DB --> GRID
    DB --> CNT
    HDB --> GR
    HDB --> CT
    HDB --> SEA
    KMD --> CNT
    SEG --> RI
    GR --> SEA
    GR --> BUF
    CT --> GR
    SEA --> BUF
    BUF --> BND
    BUF --> CNT
    KDT --> POL
    KDT --> BND
    KDT -.-> BUF
    ALGO --> COMMON
    SEARCH --> COMMON
    DATA --> COMMON
```

- **`common`** - distances, statistics, sorting, sampling, silhouette, `Timer`, OpenMP helpers.
- **`datastruct`** - the indexers (a KD-tree and a sparse grid, both `radius_index`; the tree is also
  `knn_index`), their policies and bounds, spanning trees, cluster trees, containers, and the range
  image views.
- **`search`** - the traversals and the buffers that decide which nodes a query visits. The layering is
  not strict: `BoruvkasAlgorithm` and `CoreDistances` in `datastruct` run on the traversers and buffers,
  the KD-tree's node view includes `StaticBuffer` (dashed), and `EdgesBuffer` uses the spanning tree's
  edge types.
- **`ffcl`** - the clustering algorithms: HDBSCAN and the MST over a traverser, DBSCAN over a radius
  index (a tree or a grid), KMeans and KMedoids over the samples themselves; and the segmentation, which
  is a layer over a range image.

### HDBSCAN, the most involved path

```mermaid
flowchart LR
    A["samples + indices"] --> B["KDTree build<br/>(by the caller)"]
    subgraph P["HDBSCAN::predict"]
        subgraph M["BoruvkasAlgorithm::make_tree_2<br/>(make_tree for a SingleTreeTraverser)"]
            C["core distances<br/>k-NN through the traverser"] --> D["Boruvka MST<br/>mutual reachability"]
        end
        D --> E["single linkage tree<br/>dendrogram from the MST"]
        E --> F["condensed tree<br/>min_cluster_size"]
        F --> G["flat cluster labels"]
    end
    B --> C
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
# install into a scratch prefix, then build and run a find_package consumer against it
CXX=g++ ./scripts/check-install.sh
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
`-fopenmp -DTHREADS_ENABLED=true` for the OpenMP loops; without them every helper is sequential. The
headers need none of the configuration macros: without them `THREADS_ENABLED` and `VERBOSE` are off and
`FFCL_VALIDATE_INPUT` is on, and no header compares an undefined macro, so a `-Wundef -Werror` build
compiles them. Every build of this project checks that with two object targets over a source that
includes every header without the macros: `ffcl_header_macro_check_serial` (without OpenMP) and
`ffcl_header_macro_check_openmp`.

With CMake, either build FFCL inside your project or install it once and find it. Inside your project,
`add_subdirectory(ffcl)` or FetchContent gives you the `ffcl::ffcl` target. Installed, it is a CMake
package:

```sh
cmake -B build -DCMAKE_BUILD_TYPE=Release ffcl && cmake --build build
cmake --install build --prefix /opt/ffcl   # headers, the vendored rapidjson, the library, the CMake package
```

```cmake
find_package(ffcl REQUIRED)                  # with /opt/ffcl in CMAKE_PREFIX_PATH
target_link_libraries(my_node PRIVATE ffcl::ffcl)
```

Either way the target brings the include paths (the installed rapidjson sits under
`include/ffcl/third_party`, so it never shadows a system copy), C++17, OpenMP and the values of
`THREADS_ENABLED`, `VERBOSE` and `FFCL_VALIDATE_INPUT` that FFCL was configured with. An installed
package keeps the values of the configure it was installed from; for other values, configure and
install again. The install rules are generated when FFCL is the top-level project (`-DFFCL_INSTALL=ON`
adds them under `add_subdirectory`). The project has no version number yet, so `find_package(ffcl
<version>)` does not find the package; `find_package(ffcl)` does. The `InstallTest` unit test installs
the build into a scratch prefix and builds `test/install`, a project that only uses `find_package`.

### With CMake

`ffcl` is a CMake target that carries its usage requirements: the include path, C++17, OpenMP and the
`THREADS_ENABLED` / `VERBOSE` / `FFCL_VALIDATE_INPUT` values it was configured with. Link `ffcl::ffcl`
and nothing else has to be set by hand.

```cmake
# in the same build tree
add_subdirectory(ffcl)                        # or FetchContent_MakeAvailable(ffcl)
target_link_libraries(app PRIVATE ffcl::ffcl)
```

Or install it once and use it from any project:

```sh
cmake -S ffcl -B ffcl/build -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX=/opt/ffcl
cmake --build ffcl/build -j && cmake --install ffcl/build
```

```cmake
find_package(ffcl CONFIG REQUIRED)            # or find_package(ffcl 0.1 CONFIG REQUIRED)
target_link_libraries(app PRIVATE ffcl::ffcl)
```

The install tree holds the headers (the vendored rapidjson under `include/ffcl/third_party`, so an
installed FFCL never shadows a system rapidjson), the shared library, the licence and the CMake
package in `lib/cmake/ffcl`, with a version file so a consumer can ask for a minimum version. The
package version is `0.1.0` until the project declares a release; bump `project(ffcl VERSION ...)`. The
rules are generated only when FFCL is the top-level project, so an `add_subdirectory` consumer does not
install FFCL's tree with its own; `-DFFCL_INSTALL=OFF` turns them off explicitly.
`scripts/check-install.sh` installs into a scratch prefix and builds a project that only knows
`find_package(ffcl CONFIG REQUIRED)`, with the compiler and options it is given:

```sh
CXX=g++-16 ./scripts/check-install.sh -DTHREADS_ENABLED=true
```

Your samples do not have to live in a `std::vector`. Anything contiguous and random-access works, so
a buffer you already own is passed as it is:

```cpp
float*          points     = sensor_buffer;      // x0 y0 z0 x1 y1 z1 ... row-major
const std::size_t n_samples  = sensor_count;
const std::size_t n_features = 3;

auto indices = std::vector<std::size_t>(n_samples);
std::iota(indices.begin(), indices.end(), std::size_t{0});

float* const last = points + n_samples * n_features;

// The template arguments are spelled out: g++ 11 cannot deduce them from the constructor.
using IndexerType = ffcl::datastruct::KDTree<std::vector<std::size_t>::iterator, float*>;
auto indexer      = IndexerType(indices.begin(), indices.end(), points, last, n_features);
```

The same holds for the algorithms that take samples without an indexer:
`kmeans.fit<ffcl::Lloyd>(points, last, n_features)`. Only the index array is the library's own
storage; the samples stay where they are.

`<ffcl.hpp>` pulls in the clustering algorithms, the search layer, `datastruct` and `common`; for one
algorithm only, use its umbrella: `<ffcl/kmeans.hpp>`, `<ffcl/dbscan.hpp>`, `<ffcl/hdbscan.hpp>`,
`<ffcl/kmedoids.hpp>`, `<ffcl/search.hpp>`, `<ffcl/datastruct.hpp>`, `<ffcl/common.hpp>`. The range
images and the segmentation are not in `<ffcl.hpp>` or `<ffcl/datastruct.hpp>`: include
`<ffcl/range_image.hpp>` or `<ffcl/range_segmentation.hpp>`. Each umbrella pulls in its own headers,
and nothing from `benchmark/` or `test/`.

The tree-based algorithms follow the same shape: build an indexer over your samples once, then call the
algorithm; KMeans and KMedoids take the samples directly. The examples below are complete and compile
on their own; each includes its umbrella header plus the one or two headers it uses from elsewhere
(the KD-tree, the silhouette, the spanning tree).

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

With `n_init` above one, the restarts are ranked by inertia, the sum of squared distances from every
sample to its centroid, as scikit-learn does. `total_deviation()` on either algorithm is still the sum
of the unsquared distances.

### KMedoids

`FasterPAM` (the default), `FasterMSC`, and `ffcl::pam::build` for the initial medoids. Medoids are real
samples rather than means, which makes the result robust to outliers; usually what you want on a
laser scan.

Every `fit` starts afresh, never from the previous fit: from the centroids given to the constructor when
there are some, otherwise from `n_init` new starts of the initializer. A start, from the constructor or
from the initializer, has to be `n_centroids` rows of `n_features` values (and finite, with
`FFCL_VALIDATE_INPUT`), or the fit throws `std::invalid_argument`. `predict` and `forward` take the
feature count of the fit and throw for another one. Integral samples work with the default k-means++
start, which draws on weights in `double`; the centroids are then held in the integral type too.

`Options().seed(s)` makes the random starts reproducible: every fit with the same seed draws the same
starts, and so returns the same centroids, with the same standard library (libstdc++ and libc++
implement the standard distributions differently, so they draw different starts from one seed). Without
a seed, each fit seeds its engine from `std::random_device`. An initializer gets the fit's engine when it
takes one as its fifth argument, `(first, last, n_features, n_centroids, engine)`;
`kmeansplusplus::make_centroids`, `common::math::random::init_uniform` and `init_spatial_uniform` do,
also when passed as function pointers. One that takes only four arguments still works, but the seed
does not reach its draws.

### KMedoids

`FasterPAM` (the default) and `FasterMSC`. The initial medoids are drawn at random, `n_init` times
(1 by default), and the best restart is kept; to start from the greedy `pam::build` medoids instead,
pass them to the constructor:
`KMedoids<dType>(2, std::get<1>(pam::build(data.begin(), data.end(), n_features, 2)))`. Medoids are real samples
rather than means, which makes the result robust to outliers; usually what you want on a laser scan.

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

`predict` labels every input sample with the position of its nearest medoid in the list `fit` returned,
and `forward` returns the distance to that medoid. A fit on a sample range keeps the medoids'
coordinates, so both label new samples as well, like KMeans, provided they have the fitted feature count;
another one throws `std::invalid_argument`. A `PairwiseDistanceMatrix` holds only the distances between
its own samples, so the matrix forms of `predict` and `forward`, and the range forms after a fit on a
matrix, label only the fitted samples and throw for another sample count. Medoids given to the
constructor and not yet fitted are sample indices into the range or matrix passed.

Every `fit` starts from the constructor's medoids when there are some, otherwise from `n_init` new
random draws; never from the previous fit. `Options().seed(s)` makes the draws reproducible, as for
KMeans. `FasterPAM` takes a swap only when it lowers the total
deviation by more than the rounding of the loss (`epsilon * loss` for floating point distances, more
than 0 for integral ones), so two medoid sets of equal loss do not swap back and forth until `max_iter`.
`FasterMSC` takes no absolute tolerance on its distance ratios, so a distance below the type's epsilon
is not read as 0 and the medoids do not depend on the scale of the samples. It adds its ratios up in at
least `double` and takes a swap only when the swap improves the silhouette loss by more than the rounding
of that sum (`162 n² epsilon` of the sum type for `n` samples, whatever the scale), so tied medoid sets do
not swap back and forth either and the fit stops on a medoid set no single swap improves by more.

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

`silhouette()`, `cohesion()` and `separation()` take one integral label per sample, each in
`[0, n_samples]` (clusters numbered from 0, or from 1 with 0 for noise); another label count or a label
outside that range throws `std::invalid_argument`, whatever `FFCL_VALIDATE_INPUT` is. Every label value
is a cluster, 0 included, so DBSCAN's noise label would be scored as one more cluster. A sample alone in
its cluster scores 0, and so does every sample when there is a single cluster. The scores are in the
feature type when it is floating point and in `double` for integral features.

### DBSCAN

Grid-accelerated for floating-point features up to 3 of them (`max_features`) and a positive radius,
even when it is handed a KD-tree over the whole dataset; integral features, more features, a zero radius
and a tree over a subset of the samples take the tree traversal. The dispatch is automatic. `radius` and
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

Label `0` is noise; the two blobs become clusters `1` and `2`. A tree over a subset of the samples gets
one label per indexed sample, in ascending sample index, and an index over no sample gets none.

`DBSCAN<>` keeps its radius as a `double` and builds its grid or tree with the radius in the samples'
feature type, converted so that the neighbours stay the same: a radius beyond that type's range becomes
its largest value, a positive radius below the smallest positive value of a floating-point type becomes
that value (so duplicates stay neighbours), and for integral features the radius is rounded up. A
negative or non-finite radius throws `std::invalid_argument`.

The grid has limits of its own beyond the feature type and count: its padded cell keys must fit in 64
bits, and it must have fewer than 2^32 rows and fewer than 2^32 cells along its last axis. When the
data's extent breaks one of them, `DBSCAN<>` and `DBSCAN<KDTree>` fall back to the tree; a
`GridIndexer` you build yourself throws `std::invalid_argument`, as it does for integral features. A
grid also answers only the radius it was built with: its `range_search` throws for another radius or
for a query of another feature count, and `DBSCAN<GridIndexer>`, `GridDBSCAN` and `TreeDBSCAN` over a
grid take the grid's radius when theirs is unset and throw when it differs. `max_features` can be raised
above 3, but the cell neighbourhood is enumerated over (2·reach + 1)^d cell offsets with
reach = ⌈√d / 0.9⌉: 2 401 at four features, 117 649 at six, 43 million at eight. Above 2^24 offsets
(from eight features on) the grid is not built: `DBSCAN<>` and `DBSCAN<KDTree>` take the tree, and a
`GridIndexer` throws. The 4-D benchmark datasets already cluster slower on the grid than on the tree,
so measure before raising it.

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

Label `0` is noise, and the clusters are numbered `1`, `2`, ... in the order of their smallest sample
index; here the two blobs are `1` and `2`. The tree has to index every sample, because the hierarchy
spans the whole dataset: a tree over some of the samples throws `std::invalid_argument` (DBSCAN, by
contrast, clusters such a subset), and a tree over none gives no label.

The defaults are `k_nearest_neighbors(1)`, `min_cluster_size(5)`, `allow_single_cluster(true)` and
`return_leaf_nodes(false)`. They are not scikit-learn's: there `min_samples` defaults to
`min_cluster_size` and `allow_single_cluster` to false. With `k = 1` every core distance is 0, so the
hierarchy is plain single linkage, and data without a split worth keeping comes back as one cluster
rather than as noise. `k_nearest_neighbors(5).allow_single_cluster(false)` matches the reference defaults.

The rest follows the reference implementation. A merge at distance `d` is at `λ = 1 / d` in the
condensed tree, and one at distance 0 (duplicate samples) at `λ = ∞`, so the selection does not depend
on the scale of the data. When the root is selected as the single cluster, it keeps every sample that
is still in it at its last `λ`, the ones that leave at that value included; the samples that fell out
earlier are noise. One difference: with `return_leaf_nodes(true)` and `allow_single_cluster(true)`, a
hierarchy in which no split reaches `min_cluster_size` is one cluster, where the reference returns every
sample as noise.

The stages are usable on their own. `datastruct::SingleLinkageClusterTree`, built from a spanning tree,
gives a flat clustering at `cut_level`: the merges up to and including the cut are kept, every merge
above it is cut, a cluster of fewer than `min_cluster_size` samples is noise, and the clusters are
numbered like HDBSCAN's. `datastruct::CondensedClusterTree::Options` defaults `allow_single_cluster` to
false, unlike `HDBSCAN::Options`.

### Minimum spanning tree

`make_tree` is the single-tree Borůvka step, `make_tree_2` the dual-tree one; both over mutual
reachability, both exact. The dual tree is several times faster and is what HDBSCAN uses. Both need a
tree over every sample: one over some of them throws `std::invalid_argument`, one over none gives the
empty tree. To build the tree of a subset, copy its samples into a dataset of their own.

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

    // The traverser is the strategy: DualTreeTraverser (HDBSCAN's default) or SingleTreeTraverser.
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
the farther of the two rays and the segment joining the two points exceeds a threshold
(`angle_threshold`, in radians, 10 degrees by default). That angle depends only on the ratio of the two
ranges and on the angle between the rays, so one threshold holds near and far. The connected
components of that relation are the clusters.

```cpp
#include <ffcl/range_segmentation.hpp>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <vector>

int main() {
    const std::size_t n_columns = 4;
    // Quantized millimetres, three rows of four, row-major, 0 meaning "no measurement". The last column
    // is a background two metres behind the rest.
    std::vector<std::uint16_t> depth = { 1000, 1000, 1000, 3000,
                                         1000, 1000, 1000, 3000,
                                         1000, 1000,    0, 3000 };

    // A uniform grid. The angles are in radians: 2 degrees of vertical and 4 of horizontal field of view,
    // 1 degree between rows and between columns, so 3 rows of 4 columns, the shape of the image.
    const double degree   = ffcl::datastruct::kPi / 180.0;
    auto         geometry = ffcl::datastruct::SensorGeometry(2.0 * degree, 4.0 * degree, 1.0 * degree);
    auto         image    = ffcl::datastruct::make_range_image_view(depth.begin(), depth.end(), n_columns, 0.001);

    // The label type is the third parameter; the geometry is the fourth and defaults to SensorGeometry.
    using SegmentationType = ffcl::RangeSegmentation<std::uint16_t, std::size_t, std::uint32_t>;
    auto segmentation      = SegmentationType(geometry, SegmentationType::Options().angle_threshold(10.0 * degree));

    std::vector<std::uint32_t> labels(depth.size());
    const auto n_clusters = segmentation.predict(image, labels);
    std::cout << n_clusters << " clusters\n";
    for (std::size_t i = 0; i < labels.size(); ++i) std::cout << labels[i] << ((i + 1) % n_columns ? ' ' : '\n');
}
```

It prints `2 clusters`, then the labels row by row: `1 1 1 2`, `1 1 1 2`, `1 1 0 2`. The range jump to
the background separates the last column, and the pixel without a measurement stays 0. The geometry has
to describe the image exactly: a row or column count that differs from the image's throws
`std::invalid_argument`, and so does a vertical field of view above pi or a horizontal one above two
pi, which is what an angle in degrees usually gives.

The four `predict` overloads cover a full frame, a masked frame, a caller-owned label buffer and a
caller-owned buffer plus mask. In an unsigned integer buffer a value of 0 is "no measurement"; in a
`float` or `double` buffer NaN, infinities and values of 0 or below are. Such a pixel never joins a
cluster, and neither does one outside `range_limits` or of class 0 in the mask. The segmentation is a
few row-major passes over the image around a union-find, so it is linear in the pixel count.

Both range limits are inclusive, also for a quantized buffer: with `range_limits(0.3, 5.1)` a 16-bit
pixel of 5100 mm is kept, although 5.1 / 0.001 is not exactly 5100 in `double`. The label type has to be
an unsigned integer other than `bool`, checked at compile time. The stencil's `reach` is limited only on
a geometry that wraps its columns (a full turn): there twice the reach has to be below the column count,
or the constructor throws `std::invalid_argument`. Without wrap a longer reach only finds no neighbour
past the last column, so a one-column image is fine. The options are set through their setters or
their public fields; the sine of the angle threshold is derived again whenever the options are applied,
so assigning `angle_threshold_` directly works too. `Options` is not an aggregate, so a braced list of
values such as `Options{theta}` does not compile, as on the C++23 branch.

The per-component scratch (one size and one label per component) is kept on the object and reused
from frame to frame: a frame allocates only when it has more components than the frame before it.
That makes the object stateful, so do not call `predict` on one object from two threads at once.

## Where the results are

- [`benchmark/README.md`](benchmark/README.md) - FFCL's own numbers on the generated 1-, 2-, 3-, 4- and
  10-D datasets, one and six threads.
- [`benchmark_references/README.md`](benchmark_references/README.md) - the same matrix against the
  other libraries FFCL is compared with.

Each file is regenerated from the per-cell JSON files by `make_tables.py` in the `scripts/` directory
next to it, so it records the machine and the exact settings of the run it describes.

## Accuracy and precision

FFCL is templated on the value type, which it takes from your sample iterator (KMeans and KMedoids take
it as their template argument); the examples use `float`. There is **no tolerance and no precision
guarantee**: every comparison is exact in the type you instantiate, and nothing more.

- Distances are computed in the feature type. For `float` features a squared Euclidean distance is a
  `float` sum (folded with `std::fma` for two to four features); for `double` features it is a `double`
  sum.
- DBSCAN's neighbour test is `squared_distance < radius * radius`. The radius is squared in `double`, where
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
- Nothing here is guaranteed to be bit-reproducible across builds or architectures. Without
  `Options().seed(s)`, KMeans' and KMedoids' random starts change from one run to the next: the engine
  is seeded from `std::random_device`.

Practical advice: when the epsilon margin is thin; points deliberately placed near the boundary, or
`eps` chosen from a k-distance plot where the knee is flat; use `double`. When the clusters are well
separated relative to `eps`, `float` is fine and halves the memory traffic.

## Non-finite input

Depth images, stereo disparity maps and some lidar drivers produce NaN at invalid pixels and infinite
coordinates at saturated ones. FFCL does **not** treat those as data: **filtering non-finite samples is
the caller's responsibility.** With `FFCL_VALIDATE_INPUT` on (the default) the samples are checked where
they enter the library and the query points where a traverser answers them, and a non-finite value throws
`std::invalid_argument` with a message that names the contract. The samples are checked by the `KDTree`
and `GridIndexer` constructors, `DBSCAN::predict` on a sample range, `KMeans::fit`, `predict` and
`forward` and its initial centroids (from the constructor or the initializer), the same three of
`KMedoids` on a sample range, the `PairwiseDistanceMatrix` constructor and `silhouette()`; the queries by
`SingleTreeTraverser`, `DualTreeTraverser`, `KDTree::range_search` and `KDTree::k_nearest_neighbors`.
`RangeSegmentation` reads a non-finite pixel as "no measurement" instead of throwing.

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
caller precondition whose result is unspecified (a NaN sample can, for instance, share a grid cell and
join a DBSCAN cluster, where the tree path leaves it noise), and the Borůvka iteration bound is the only
remaining safety net. The measured cost at n = 10 000, 2-D, one thread, over 15 runs, is +1.2% on the
tree build, +0.8% on a KMeans fit, +0.5% on DBSCAN and below the noise floor on k-NN, radius search,
HDBSCAN and KMedoids. The per-query check does not show up in the k-NN or radius rows at all.

Integral features have the same switch around a second constructor check: the squared Manhattan
diameter of the samples' bounding box has to fit in the feature type, otherwise a distance would
overflow. It is one `O(d)` pass over the root box, not a check inside the distance loop, and it measures
as free (within run-to-run noise) on a 10 000-sample `int` tree. The queries get the same check: an
integral query so far from the samples that its squared Manhattan distance to one of them would overflow
throws, in the traversers and in the KD-tree's two searches, at `O(d)` per query. With the switch off,
both bounds are the caller's precondition too.

Shape checks are not behind the switch: a wrong shape reads out of bounds instead of giving a wrong
number, and each is `O(1)` per call. Every algorithm, index, distance matrix and silhouette entry point
that takes `(first, last, n_features)` throws `std::invalid_argument` when `n_features` is 0 or does not
divide the number of values. A query must have the index's feature count: in the traversers, in
`KDTree::range_search` and `KDTree::k_nearest_neighbors`, in `GridIndexer::range_search`, and between the
two trees of a dual-tree query. KMeans and KMedoids `predict` and `forward` take the fitted feature
count, and the silhouette takes one label per sample.

The alternative; letting a NaN through; is worse than an exception: with a NaN coordinate the Borůvka
loop never merges a component. With the switch off, the iteration bound stops it after `n` steps and
`make_tree`, `make_tree_2` and HDBSCAN throw `std::runtime_error` ("Boruvka did not converge") instead
of returning a tree.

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
mkdir -p fuzz/corpus
./fuzz/build/ffcl_fuzz_clustering -max_total_time=300 fuzz/corpus fuzz/seeds
```

libFuzzer does not create the corpus directory; without the `mkdir` it stops at once with
`The required directory "fuzz/corpus" does not exist`. Where clang is installed only as a versioned
binary, pass that name instead (`-DCMAKE_CXX_COMPILER=clang++-21`).

The input is a small structured record rather than raw bytes; sample count, feature count,
coordinates with reserved values for NaN and ±Inf, `eps`, `min_samples`, `k` - so the degenerate cases
are reached on purpose. It asserts only the invariants that must hold for any accepted input: a label
per sample, every label in range, at most `n` clusters, and the DBSCAN connectivity guarantee that two
core points within `eps` of each other carry the same label. `fuzz/seeds` holds ten hand-written seeds;
`fuzz/corpus` is where a run accumulates coverage and is gitignored.

A seven-minute run (1 732 374 executions, 989 corpus entries, `-timeout=15`) found no crash, no hang
and no invariant violation. The bugs the fuzzer would have caught; the empty-input `KMeans` segfault
and the `HDBSCAN` hang on NaN; were found first by the degenerate-input tests and are fixed.

## Continuous integration

`.github/workflows/ci.yml` runs on every push to `main`, on every pull request and once a week. Nothing
in it is a benchmark: the timing tables come from a quiet machine, not from a shared runner.

| job | what it runs |
| --- | --- |
| `gcc` | g++ 11, 13, 15 and 16, Release with threads; g++ 16 Debug with threads; g++ 16 with `FFCL_VALIDATE_INPUT=OFF` |
| `clang` | clang 21 with libstdc++, with libc++ and with `-DFFCL_SANITIZE=address,undefined` |
| `build-types` | `scripts/check-build-types.sh`: Debug, Release, RelWithDebInfo and MinSizeRel, with their flags checked |
| `format` | `clang-format --dry-run --Werror` over every tracked `.hpp` and `.cpp`, with clang-format 23.1.5 |
| `install` | `scripts/check-install.sh`: install into a scratch prefix, then build and run a `find_package(ffcl CONFIG REQUIRED)` consumer (part of the `gcc-16` and `clang-21` rows) |
| `fuzz` | one minute of `ffcl_fuzz_clustering` from `fuzz/seeds` |
| `macos` | the Xcode clang and libc++ with libomp from Homebrew, Release and Debug |
| `windows` | MSVC, Release with threads; advisory until it has passed once |

The GCC rows run in the official `gcc:N` containers, which pin the exact compiler and are published
for amd64 and arm64; clang 21 comes from apt.llvm.org on the `ubuntu-24.04` runner. `ci/install-toolchain.sh`
installs one toolchain per job. The build directories are cached, keyed on the compiler and the sources,
so a push rebuilds only what it changed. A push takes about 20 minutes of runner time in parallel jobs.

## Compiler flags and deployment

Release builds use `-O3`, not `-Ofast`, and do **not** pass `-march=native` unless you ask.

**`-Ofast` is wrong for this library.** It implies `-ffinite-math-only`, under which the compiler may
assume that no value is NaN or infinite. `std::isnan()` and `std::isfinite()` are then folded to a
constant and every NaN check in your code silently stops working. The library's own check reads the
exponent bits, so it still rejects a non-finite value that reaches it in memory, but the distance
arithmetic itself may already have been optimised on the assumption that the value cannot occur. The
regression test is `DistancesTest.NaNPropagatesThroughTheSquaredEuclideanDistance`: it passes under
`-O3` and fails under `-Ofast`. `-O3` keeps IEEE semantics. The library's other non-finite checks (edge
weights in Borůvka, the grid's radius) read the bits too, so their tests pass under `-Ofast`. With
`-DFFCL_OPTIMIZATION_FLAGS=-Ofast` the unit tests fail in two places, both by design: that test, and
`PAMBuildTest.MatchesTheGreedyBruteForce`, whose exact tie between two candidates the reassociated sums
break the other way. That holds for g++ 11 and for g++ 16 with `THREADS_ENABLED`. With g++ 16 without
`THREADS_ENABLED` the test build does not get that far: `-Ofast` makes g++ report a
`-Wmaybe-uninitialized` inside libstdc++'s `std::binomial_distribution` (`bits/random.tcc`), which FFCL's
`normal_distribution` uses for integral types, reached from `DistributionsTest`, and `-Werror` stops it.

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
more to you than NaN semantics, `-DFFCL_OPTIMIZATION_FLAGS=-Ofast` still builds the library with g++; but then
filter non-finite samples yourself: the bit-level check survives, yet the arithmetic around it no
longer has to preserve NaN semantics. clang 21 does not build it: it deprecates `-Ofast`, and under
`-Werror` the warning stops the build. `-O3 -ffast-math` does not get round that, because clang then
rejects every use of infinity in the headers (`-Wnan-infinity-disabled`, first in `KDTree.hpp`).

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

**`-fno-exceptions` is not compatible.** The library throws `std::invalid_argument` on every violated
precondition (non-finite input, a bad option, `n_medoids > n_samples`, a feature count that does not
divide the samples or does not match the index or the fit, a grid radius other than the grid's, a tree
over part of the samples for HDBSCAN, a range image that does not match its geometry),
`std::runtime_error` when Borůvka does not converge, and `std::overflow_error` and `std::out_of_range`
in the range-image code, so a build with exceptions off does not compile: g++
rejects the first `throw` it instantiates ("exception handling disabled"). `-fno-rtti` is fine: nothing
in the headers uses `typeid` or `dynamic_cast`.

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
`FFCL_VALIDATE_INPUT`. A consumer that links `ffcl` (with `add_subdirectory`, FetchContent or
`find_package` on an installed copy) gets the same switches the library was configured with. A
consumer that copies the headers instead has to define them itself.

`FFCL_VALIDATE_INPUT`. A consumer that links `ffcl::ffcl` (with `add_subdirectory`, FetchContent or
`find_package` on an installed copy) gets the same switches the library was configured with; a consumer
that copies the headers gets the defaults (threads and timings off, validation on) unless it defines them
itself.

**Sanitizers belong in CI, not in a deployment build.** `-DFFCL_SANITIZE=address,undefined` is a
debugging configuration (see [Sanitizers](#sanitizers)); it costs run time and memory and is not what a
robot should run.

**`_GLIBCXX_ASSERTIONS` is process-wide.** It changes inline code in the libstdc++ headers, so every
translation unit in the process has to agree. Do not enable it in your package while linking a prebuilt
dependency that was compiled without it; the two then see different definitions of the same inline
functions.

## Releasing

Two lines are released, and a tag names the one it belongs to:

| branch | tag | `project(ffcl VERSION ...)` |
| --- | --- | --- |
| `main` (C++17) | `v0.1.0` | `0.1.0` |
| `ffcl-gcc16` (C++23) | `v0.1.0-cxx23` | `0.1.0` |

The version is the same on both because the feature set is: the algorithms, the API shape and the
results match, and only the standard and the spellings of the views differ. The `-cxx23` suffix marks
the forward-looking line, which semver reads as a pre-release of the same number.

Tag from the branch, never from a merge commit, and never move a published tag: a downstream
`find_package(ffcl 0.1)` has already cached the version file. Tag wrong and cut the next patch instead.

```sh
git switch main      && git tag -a v0.1.0        -m "C++17 line, v0.1.0"
git switch ffcl-gcc16 && git tag -a v0.1.0-cxx23 -m "C++23 line, v0.1.0"
git push origin v0.1.0 v0.1.0-cxx23
```

`project(ffcl VERSION ...)` in `CMakeLists.txt` is what `find_package(ffcl <version>)` checks, so bump it
in the same commit that is tagged. The generated `ffclConfigVersion.cmake` uses `SameMajorVersion`.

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
- **x86 only.** No aarch64 numbers (Jetson, Graviton) and no NEON tuning.
- **No `package.xml`.** The install / `find_package` rules are there, but a colcon workspace still
  needs a `package.xml` with `<build_type>cmake</build_type>` next to them.
- **aarch64 is untested.** CI runs on x86-64 only so far; the same workflow can be pointed at
  `ubuntu-24.04-arm`, and the `gcc:N` images exist for arm64. Also untested: clang older than 21, g++
  12 and 14 on this branch, and MSVC (the Windows job is advisory until it has passed once). The
  benchmark numbers in this README predate the audit fixes.

- **The KD-tree build is not seedable.** The largest-variance axis is estimated on a random sample of
  the node, and the random-axis policy draws its axis, both from the calling thread's engine, so two
  builds over the same data can split differently. Exact queries find the same neighbours (up to ties at
  equal distance); the tree shape, the order of equal-distance neighbours and the timings can differ.
  `common/math/random/Engine.hpp` already provides seeded engines; a `seed` option on the tree's
  `Options`, passed to the axis policies, would make a build reproducible.
- **No CI script in the repository.** The compiler/build-type matrix is run by hand, so a warning or a
  test failure on one compiler can come back unnoticed.
- **KMeans ranks restarts by the sum of unsquared distances**, not by inertia (the sum of squared
  distances) as scikit-learn does. The choice is deliberate but differs from the usual convention.
- **`pam::` and `kmeans::utils` sit outside `ffcl::`**, in the global namespace. Moving them would break
  the API.
- **aarch64 is untested.** So are clang older than 21, g++ 12 to 15 on this branch, and Windows and
  macOS. The benchmark numbers in this README predate the audit fixes.
- **`RangeSegmentation` allocates two small vectors per frame**, one entry per connected component. A
  label type other than `std::uint32_t` also allocates a scratch buffer of one word per pixel per frame,
  and the two overloads that return a `std::vector` allocate the label vector. Only the link table is
  computed once per geometry and options.

## Requirements and caveats

- **C++17**, no dependencies other than the vendored `rapidjson` used for tree serialization.
- **g++ 11 or later, clang 21 or later, or MSVC.** MSVC takes the same options with its own flags
  (`/W4 /WX`, `/std:c++17`, `/openmp:llvm`, `/O2`); `-pg` and the sanitizer set differ there, see
  `CMakeLists.txt`.
- **`<mdspan>`** is not needed on this branch: `common/Mdspan.hpp` provides a fallback and the range
  image views use it. The C++23 branch uses the standard library's when it has one.

- **`<mdspan>`** is not needed on this branch: no library header includes it. `common/Mdspan.hpp` is a
  C++17 fallback with the same API shape as the C++23 branch's views (`view(i, j)` for `view[i, j]`),
  declared as `ffcl::mdspan`, `ffcl::extents`, `ffcl::dextents`, `ffcl::layout_right`, `ffcl::layout_left`,
  `ffcl::default_accessor` and `ffcl::dynamic_extent` (never in `namespace std`, which a program may not
  add to), tested by `MdspanTest`; the range image views do not use it, they index the buffer themselves
  (`RangeImageView::value(row, column)`). The C++23 branch uses the standard library's when it has one.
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
  the constructor checks it once and throws `std::invalid_argument` otherwise, and the traversers and
  the KD-tree's searches check a query point the same way. Large `int` coordinates need `int64_t`
  features or floating point.
- **`FFCL_VALIDATE_INPUT`** (ON by default) controls the non-finite sample/query checks and the integral
  distance-bound checks. Turn it off only when the caller guarantees finite input and in-range integral
  coordinates; see [Non-finite input](#non-finite-input). The shape checks (feature counts, label
  counts) stay on either way.
- **Indexers are not consumed.** `DBSCAN::predict` takes the indexer by `const` reference.
  `HDBSCAN::predict`, `make_tree` and `make_tree_2` take a forwarding reference: an rvalue is moved into
  the traverser, an lvalue is copied (a `KDTree` copy shares its nodes) and stays usable.
