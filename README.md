# FFCL

**FFCL** is a header-only C++23 clustering library built with robotics in mind, so it is tuned for
the 2- and 3-dimensional data that point clouds, laser scans and localisation pipelines produce; and
it stays correct and fast up to 4 dimensions and beyond.

It is a **competitive** library. On the workloads measured in
[`benchmark_references/README.md`](benchmark_references/README.md) it is among the best of the eight
reference libraries in those tables: first or second on DBSCAN in every cell, first on the condensed
cluster tree up to 3 dimensions, and first or second on the mutual-reachability minimum spanning tree,
within about 1.6x of the fastest library up to 4 dimensions but up to 3.7x behind at 10. No reference
completes full HDBSCAN (flat labels), so that row has no ranking. It is behind on raw KD-tree
construction, on single-threaded k-nearest-neighbour and radius queries, and on single-threaded KMeans,
where specialised header-only trees and other libraries still win.

Treat those rankings as indicative rather than absolute. **Deciding which clustering library is
"best" is genuinely hard, because the answer depends on the distribution of the data** - density,
dimension, cluster shape, duplicates, and whether the workload is a build, a query or a full
clustering. The tables in [`benchmark/README.md`](benchmark/README.md) report FFCL alone across seven
dataset shapes; [`benchmark_references/README.md`](benchmark_references/README.md) reports the
side-by-side comparison, with the exact settings, so you can judge whether your own data resembles
any of them.

Samples are passed as a **samples view**, a row-major `ffcl::mdspan` over a buffer you already hold:
a `std::vector`, a raw `float*` from a sensor or a point-cloud library, the `data()` of an
`Eigen::Matrix3Xf` (one point per column; a pointer is wrapped in a `std::span`).
`make_samples_view` builds one from any contiguous range and the number of features - there is no
conversion step and your samples are never copied. The clustering algorithms take `float` or `double`
features; the KD-tree and its searches also take signed integers. There is nothing to link beyond a
C++23 compiler and, optionally, OpenMP.

It covers the whole path from a spatial index to labels: a KD-tree with pluggable axis-selection and
splitting policies, k-nearest-neighbour and radius search with pruning buffers, DBSCAN, HDBSCAN,
KMeans, KMedoids, a Borůvka minimum spanning tree over mutual reachability, and the silhouette method.
It also covers the step before that: a range image built from a depth or disparity buffer, and the
Bogoslavskyi-Stachniss segmentation that turns one into clusters. Ground removal is not part of it:
remove the ground first, or filter it out with a class mask.

## Two branches

| branch | standard | compiler | what differs |
| --- | --- | --- | --- |
| `ffcl-gcc16` | C++23 | tested with g++ 16 and clang++ 21 | this branch: `std::mdspan` sample views, concepts instead of traits, three benchmark extent configurations |
| `main` | C++17 | g++ 11 or later | the released line; runs on ROS 2 Humble and Jazzy |

The algorithms, the API shape and the results are the same on both. This branch is built and
tested with g++ 16 and clang++ 21. An older compiler works as long as it accepts `-std=c++23`, because
`common/Mdspan.hpp` replaces a missing `<mdspan>` (see [Requirements](#requirements-and-caveats));
`main` is the line written for the compilers of a current LTS distribution.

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
include/ src/                the library (header-only; src/ holds two translation units)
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
| Search | `search::SingleTreeTraverser` and `search::DualTreeTraverser` over a KD-tree: k-NN, radius and dual-tree edge queries. A traverser owns the indexer and the tree walk, and validates the queries; the dual-tree one adds the shortest-edge step. The CRTP buffers (`Unsorted`, `WithMemory`, `WithUnionFind`, all deriving from `StaticBuffer`) carry the bound and the pruning rule of a single-tree query; `EdgesBuffer` is the flat, non-polymorphic buffer of the dual-tree Borůvka step. |
| Indexers | `datastruct::KDTree` models `radius_index` and `knn_index`; `datastruct::grid::SparseGrid` models `radius_index`. An algorithm constrains on the capability it needs, so a new indexer needs no algorithm rewritten. |
| DBSCAN | `DBSCAN<Indexer>` dispatches at compile time to `dbscan::TreeDBSCAN` or `dbscan::GridDBSCAN`; `DBSCAN<>` erases the index type and picks one at run time: the grid up to `max_features` (3) features and for a positive radius, the tree otherwise and whenever the grid cannot be built (a cell neighbourhood of more than 2^24 offsets, keys beyond 64 bits, or more than 2^32 rows or cells on the last axis). The thread count and `min_parallel_samples` then decide, inside each strategy, what runs in parallel. |
| HDBSCAN | `HDBSCAN<Indexer, Traverser>`: Borůvka MST over mutual reachability → single linkage tree → condensed tree → flat labels, over a tree that indexes every sample. |
| KMeans | `Lloyd`, `Hamerly` (default), k-means++ initialisation. |
| KMedoids | `FasterPAM` (default), `FasterMSC`, `ffcl::pam::build` initialisation. |

| KMedoids | `FasterPAM` (default), `FasterMSC`; random initial medoids per restart (`n_init`), or given ones, such as `pam::build`'s. |
| MST | `BoruvkasAlgorithm<Traverser>`: `make_tree` (single-tree) and `make_tree_2` (dual-tree, dual traversers only), the strategy being the traverser. |
| Range images | `SensorGeometry` (uniform or per-row elevation), `PinholeGeometry`, `RangeImage` with `RangeImageView` and `RangeMaskView`, `PixelStencil`, `PixelNeighbourhood`. |
| Segmentation | `RangeSegmentation` (and `PinholeRangeSegmentation` for a depth camera): the Bogoslavskyi-Stachniss angle criterion and connected-component labelling, four `predict` overloads. No ground removal. |
| Silhouette | Per-sample scores and their mean, for choosing k. |
| Containers and bounds | `UnionFind`, `ConcurrentUnionFind`, `PairwiseDistanceMatrix`, `PairwiseDistanceMatrixDynamic`, `grid::SparseGrid` with `grid::CellStencil` and `grid::CellAdjacency`; `bounds::Segment`, `bounds::Box` / `bounds::BoxView`, `bounds::Ball`, `bounds::UnboundedBall`. |

**Breaking:** the `pam` and `kmeans::utils` namespaces now live inside `ffcl`. `pam::build`,
`pam::utils::*` and `kmeans::utils::*` were in the global namespace; they are `ffcl::pam::build`,
`ffcl::pam::utils::*` and `ffcl::kmeans::utils::*`. A using-declaration or a fully qualified call has to
be updated; unqualified calls inside `namespace ffcl` are unaffected.

**Breaking:** `search::Searcher` and `search::TreeTraverser` are removed. Both were layers over the same
indexer: `Searcher` forwarded to `TreeTraverser`, which held the walks but only reached them through a
traverser that already owned it. There are two types now, and they are the whole search layer:

- `search::SingleTreeTraverser<Indexer>` owns the indexer and the single-tree descent.
- `search::DualTreeTraverser<Indexer>` derives from it and adds the dual descent and
  `dtt_shortest_edge`.

An algorithm that searches a tree takes one of them and constrains on the `traverser` concept; one that
needs the shortest-edge step constrains on `dual_traverser`. `DualTreeTraverser::dtt_shortest_edge` no
longer takes a query indexer alongside the query nodes: the per-subtree form takes the nodes and the
buffer, and the query tree is the one the traverser owns.

## Architecture

```mermaid
flowchart TB
    subgraph ALGO["ffcl - clustering algorithms"]
        DB["DBSCAN<br/>TreeDBSCAN · GridDBSCAN"]
        HDB["HDBSCAN"]
        KM["KMeans<br/>Lloyd · Hamerly"]
        KMD["KMedoids<br/>FasterPAM · FasterMSC · pam::build"]
        SEG["RangeSegmentation"]
    end

    subgraph SEARCH["ffcl::search - capabilities, traversers and buffers"]
        CAP["capabilities<br/>indexer · radius_index · knn_index"]
        SEA["SingleTreeTraverser<br/>DualTreeTraverser"]
        BUF["buffers<br/>Unsorted · WithMemory<br/>WithUnionFind · EdgesBuffer"]
    end

    subgraph DATA["ffcl::datastruct - indexers and containers"]
        KDT["KDTree"]
        GRID["grid::SparseGrid<br/>CellStencil · CellAdjacency"]
        POL["policies<br/>axis selection · splitting rule"]
        BND["bounds<br/>Segment · Box · Ball · UnboundedBall"]
        GR["MST · BoruvkasAlgorithm<br/>CoreDistances"]
        CT["SingleLinkage / Condensed<br/>cluster trees"]
        CNT["UnionFind · ConcurrentUnionFind<br/>PairwiseDistanceMatrix"]
        RI["range images<br/>RangeImageView · PixelStencil<br/>SensorGeometry · PinholeGeometry"]
    end

    subgraph COMMON["ffcl::common - utilities"]
        VIEW["Views · Mdspan · Constraints"]
        MATH["math/<br/>distances · statistics · sampling<br/>silhouette · Finite"]
        UTIL["algorithms/ · Timer · Parallel · Json"]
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
    GR --> CNT
    CT --> GR
    SEA --> BUF
    BUF --> BND
    BUF --> CNT
    KDT --> POL
    KDT --> BND
    DB -.-> CAP
    HDB -.-> CAP
    KDT -.-> CAP
    GRID -.-> CAP
    ALGO --> COMMON
    SEARCH --> COMMON
    DATA --> COMMON
```

Solid arrows are the dependencies the code uses; a dotted arrow is a capability: the algorithm constrains on it, the
indexer models it. KMeans uses `common` only. Two parts of `datastruct` reach up into `search`: the
MST takes a traverser and the dual-tree buffer, and the grid models the capabilities declared in
`search/Indexer.hpp`. The range images depend on the standard library only.

- **`common`** - the samples views and the `<mdspan>` fallback, the element-type concepts, distances,
  statistics, sorting, sampling, the silhouette, the finite check, `Timer`, OpenMP helpers and JSON.
- **`datastruct`** - the indexers (a KD-tree and a sparse grid, both `radius_index`; the tree is also
  `knn_index`), their policies and bounds, spanning trees, cluster trees, containers, and the range
  image views.
- **`search`** - the capabilities an indexer models, the traversals over a KD-tree and the buffers that
  decide which nodes a query visits.
- **`ffcl`** - the clustering algorithms and the segmentation. DBSCAN runs over a `radius_index`,
  HDBSCAN over a `knn_index` through a traverser, KMeans and KMedoids over the samples view, and the
  segmentation over a range image.

### HDBSCAN, the most involved path

```mermaid
flowchart LR
    A["samples view + indices"] --> B["KDTree build<br/>(the caller)"]
    B --> P["HDBSCAN::predict"]
    subgraph MST["BoruvkasAlgorithm::make_tree_2 (DualTreeTraverser)"]
        C["core distances<br/>k-NN radius"]
        D["Boruvka steps<br/>mutual reachability"]
        C --> D
    end
    P --> C
    D --> E["single linkage tree<br/>dendrogram from the MST"]
    E --> F["condensed tree<br/>min_cluster_size"]
    F --> G["flat cluster labels"]
```

The caller builds the tree and hands it to `predict`, which wraps it in the traverser. With
`SingleTreeTraverser` as the second template argument, `predict` runs `make_tree` instead.

## Building

The root `CMakeLists.txt` drives every build through `-DMODE`; only the reference suite is a separate
project.

The commands below use **g++ 16**, the compiler this branch is tested with (`clang++-21` works the
same way). Name it in `CXX`: the default `c++` of many distributions is an older g++, which takes the
`<mdspan>` fallback described under [Requirements](#requirements-and-caveats) instead.

```sh
export CXX=g++-16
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
[Non-finite input](#non-finite-input)), `-DFFCL_SANITIZE=address,undefined` builds with the
sanitizers (see [Sanitizers](#sanitizers)) and `-DFFCL_CXX_STANDARD=26` builds as C++26 (the default is
23). For the benchmark, `-DFFCL_BENCH_EXTENTS=static_features` makes the feature count of its sample
views a compile-time constant and `static` both counts (only the 10 000-sample datasets fit); the
default is `dynamic`. Benchmark datasets are generated, not versioned, one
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

The dataset script needs numpy, scikit-learn and pandas (`python3 -m pip install numpy scikit-learn
pandas` in a virtual environment, or `apt install python3-numpy python3-sklearn python3-pandas`); it
stops with the install command of the first one that is missing.

The reference suite needs the third-party libraries under `benchmark_references/`, which are
gitignored and absent from a fresh clone; there the two reference commands above succeed and build
nothing, because every adapter is skipped until its library is present.
`benchmark_references/scripts/install_references.sh`
fetches and builds them; Kokkos and ArborX are compiled from source and take a long time. See
[`benchmark_references/README.md`](benchmark_references/README.md).

## Add it to your own project

FFCL is header-only: point the compiler at `include/`, and there is nothing to build or link.

FFCL is header-only: clone it, point the compiler at `include/` and at rapidjson's `include/`, and
there is nothing to build or link.

```sh
git clone <repo> ffcl
git clone https://github.com/Tencent/rapidjson.git
git -C rapidjson checkout 297637bc0a0f00dc504dbc1a47ebdaa577f8ae19   # the commit CMakeLists.txt pins
g++-16 -std=c++23 -O3 -Iffcl/include -isystem rapidjson/include my_program.cpp
```

`-Iffcl/include` is the whole integration, provided you also add rapidjson to the include path (FFCL
fetches it into its build directory, so a plain `-I` build needs a checkout of its own) and define the
switches yourself. `src/ffcl.cpp` only gives the shared-library target a translation unit and a version
symbol; a consumer of the headers never compiles or links it. Add `-fopenmp -DTHREADS_ENABLED=true` for
the OpenMP loops; without them every helper is sequential.

### CMake: add_subdirectory, FetchContent or an installed package

The `ffcl` target carries its usage requirements PUBLIC, so linking it is enough: the include path,
C++23, OpenMP and the `THREADS_ENABLED`, `VERBOSE` and `FFCL_VALIDATE_INPUT` definitions all come with
it.

```cmake
# a checkout next to your project
add_subdirectory(third_party/ffcl)
target_link_libraries(app PRIVATE ffcl)
```

```cmake
# or an installed copy
find_package(ffcl CONFIG REQUIRED)
target_link_libraries(app PRIVATE ffcl::ffcl)
```

Install one with:

```sh
cmake -S ffcl -B ffcl/build -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX=/opt/ffcl
cmake --build ffcl/build -j && cmake --install ffcl/build
```

That writes `include/ffcl/...`, the fetched `include/ffcl/third_party/rapidjson/...` (the public headers
include it), `lib/libffcl.so` and `lib/cmake/ffcl/ffclConfig.cmake`. A consumer then configures with
`-DCMAKE_PREFIX_PATH=/opt/ffcl`. `scripts/check-install.sh` runs exactly that round trip: install to a
scratch prefix, build a small consumer against it with `find_package`, run it.

rapidjson is not part of the repository. The KD-tree, the cluster trees and `common/Json.hpp` include
it for their JSON serialization, so every program that reaches them needs its include path: the
DBSCAN, HDBSCAN, MST and KD-tree examples below, and `<ffcl.hpp>`, `<ffcl/common.hpp>` and
`<ffcl/datastruct.hpp>`. KMeans, KMedoids and the range segmentation compile without it. The CMake
build fetches the commit pinned in `CMakeLists.txt` into `<build>/_deps/rapidjson-src` and exports its
include path with the `ffcl` target.

With CMake, either build FFCL inside your project or install it once and find it. Inside your project,
`add_subdirectory(ffcl)` or FetchContent gives you the `ffcl::ffcl` target. Installed, it is a CMake
package:

```sh
cmake -B build -DCMAKE_BUILD_TYPE=Release ffcl && cmake --build build
cmake --install build --prefix /opt/ffcl   # headers, rapidjson's headers, the library, the CMake package
```

```cmake
find_package(ffcl REQUIRED)                  # with /opt/ffcl in CMAKE_PREFIX_PATH
target_link_libraries(my_node PRIVATE ffcl::ffcl)
```

Either way the target brings the include paths (rapidjson's included, installed under
`include/ffcl/third_party` so it never shadows a system copy), C++23, OpenMP and the values of
`THREADS_ENABLED`, `VERBOSE` and `FFCL_VALIDATE_INPUT` that FFCL was configured with. An installed
package keeps the values of the configure it was installed from; for other values, configure and
install again. The install rules are generated when FFCL is the top-level project (`-DFFCL_INSTALL=ON`
adds them under `add_subdirectory`). The project has no version number yet, so `find_package(ffcl
<version>)` does not find the package; `find_package(ffcl)` does. The `InstallTest` unit test installs
the build into a scratch prefix and builds `test/install`, a project that only uses `find_package`.

`src/ffcl.cpp` only gives the shared-library target a translation unit and a version symbol, and
`src/CompileCheck.cpp` instantiates every algorithm once so that a library build compiles the
templates (an object library, linked into nothing); a consumer of the headers never compiles or links
either. Add `-fopenmp -DTHREADS_ENABLED=true` for the
OpenMP loops; without them every helper is sequential. The headers need none of the configuration
macros: every build also compiles each public header without them, under `-Wundef`, with and without
OpenMP (the object libraries `ffcl_header_macro_check_serial` and `ffcl_header_macro_check_openmp`).

Your samples do not have to live in a `std::vector`. `make_samples_view` takes any contiguous range,
so a buffer you already own is passed as it is; a raw pointer is wrapped in a `std::span` first:

```cpp
float*            points     = sensor_buffer;   // x0 y0 z0 x1 y1 z1 ... row-major
const std::size_t n_samples  = sensor_count;
const std::size_t n_features = 3;

auto indices = std::vector<std::size_t>(n_samples);
std::iota(indices.begin(), indices.end(), std::size_t{0});

// A samples view is an mdspan over the buffer: no copy, and the feature count is part of the type.
auto samples = ffcl::make_samples_view(std::span(points, n_samples * n_features), n_features);

auto indexer = ffcl::datastruct::KDTree(std::span(indices), samples);
```

`make_samples_view` has three forms: run-time counts, a compile-time feature count
(`make_samples_view<3>(std::span(points, n_samples * 3))`) and both compile-time
(`make_samples_view<n, 3>(...)`). A fixed feature count is what lets the distance kernel unroll, so
prefer it when the sensor geometry is known. The buffer must be whole rows: zero features, a feature
count that does not divide the number of values, or a fully static view whose buffer does not hold
exactly `n * 3` values throws `std::invalid_argument`, whatever `FFCL_VALIDATE_INPUT` is.

The algorithms that take samples without an indexer take the view directly:
`dbscan.predict(samples)` builds the grid or the tree itself, and `kmeans.fit<ffcl::Lloyd>(samples)`.
Only the index array is the library's own storage; the samples stay where they are.

`<ffcl.hpp>` pulls in the clustering, search, data structure and common headers; the range images
and the segmentation are not part of it and have their own umbrellas. For one part only, use its
umbrella: `<ffcl/kmeans.hpp>`, `<ffcl/dbscan.hpp>`, `<ffcl/hdbscan.hpp>`, `<ffcl/kmedoids.hpp>`,
`<ffcl/search.hpp>`, `<ffcl/datastruct.hpp>`, `<ffcl/common.hpp>`, `<ffcl/range_image.hpp>`,
`<ffcl/range_segmentation.hpp>`. Each pulls in its own headers, and nothing from `benchmark/` or
`test/`.

Every algorithm follows the same shape: build an indexer over your samples once, then call the
algorithm. The examples below are complete programs; each includes its umbrella header and the header
of any other component it names (the KD-tree, the silhouette, the MST).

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
    kmeans.fit<ffcl::Lloyd>(ffcl::make_samples_view(data, n_features));

    const auto labels = kmeans.predict(ffcl::make_samples_view(data, n_features));
    for (std::size_t i = 0; i < labels.size(); ++i) std::cout << i << " -> " << labels[i] << '\n';
}
```

Swap `ffcl::Lloyd` for `ffcl::Hamerly` to use the bound-based variant: same result, fewer distance
computations per iteration.

With `n_init(k)` above 1 the restarts are ranked by **inertia**, the sum of the squared distances from
every sample to its centroid. That is the objective the iteration minimises, and the same quantity
scikit-learn reports as `inertia_`. `Lloyd::total_deviation()` and `Hamerly::total_deviation()` still
return the sum of the unsquared distances, and `inertia()` the squared one, if you want either for a
report.

### KMedoids

`FasterPAM` (the default), `FasterMSC`, and `ffcl::pam::build` for the initial medoids. Medoids are real
samples rather than means, which makes the result robust to outliers; usually what you want on a
laser scan.

Every `fit` starts afresh, never from the previous fit: from the centroids given to the constructor when
there are some, otherwise from `n_init` new starts of the initializer. A refit on other data, even with
another feature count, is therefore a fit like the first. A start has to hold `n_clusters * n_features`
values, and a fit on samples without a feature throws `std::invalid_argument`; so do `predict` and
`forward` on samples of another feature count than the centroids.

`Options().seed(s)` makes the random starts reproducible: every fit with the same seed draws the same
starts, and so returns the same centroids, with the same standard library (libstdc++ and libc++
implement the standard distributions differently, so they draw different starts from one seed). Without
a seed, each fit seeds its engine from `std::random_device`. An initializer gets the fit's engine when it
takes one as its third argument, `(samples, n_centroids, engine)`; `kmeansplusplus::make_centroids`,
`common::math::random::init_uniform` and `init_spatial_uniform` do. One that takes only two arguments
still works, but the seed does not reach its draws.

### KMedoids

`FasterPAM` (the default) and `FasterMSC`. Each of the `n_init` restarts starts from random medoids;
`ffcl::pam::build(samples, n_medoids)` computes PAM's BUILD medoids (the second element of the tuple
it returns), which can be passed to the constructor instead. Every `fit` starts from the medoids given to the constructor when there are some,
otherwise from `n_init` new random draws; never from the previous fit. `Options().seed(s)` makes the draws
reproducible, as for KMeans. Medoids are real samples rather than
means, which makes the result robust to outliers; usually what you want on a laser scan.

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
    const auto medoids = kmedoids.fit<ffcl::FasterPAM>(ffcl::make_samples_view(data, n_features));
    for (const auto medoid : medoids) std::cout << "medoid " << medoid << '\n';

    const auto labels = kmedoids.predict(ffcl::make_samples_view(data, n_features));
    for (std::size_t i = 0; i < labels.size(); ++i) std::cout << i << " -> " << labels[i] << '\n';
}
```

`predict` assigns every input sample to the nearest fitted medoid, and `forward` returns the distance to
it. A fit on samples keeps the coordinates of the medoids, so both label new data of the fitted feature
count; another feature count throws `std::invalid_argument`. A `PairwiseDistanceMatrix` holds only the
distances between its own samples, so the matrix forms of `predict` and `forward`, and the samples forms
after a fit on a matrix or before any fit, read the medoids as positions in what they are given and throw
`std::invalid_argument` when it does not hold every one of them.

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
        kmeans.fit<ffcl::Lloyd>(ffcl::make_samples_view(data, n_features));

        const auto labels = kmeans.predict(ffcl::make_samples_view(data, n_features));

        const auto scores = ffcl::common::math::heuristics::silhouette(
            ffcl::make_samples_view(data, n_features), labels);
        const auto score = ffcl::common::math::heuristics::get_average_silhouette(scores);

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
#include <cstddef>
#include <iostream>
#include <vector>

int main() {
    using dType                  = float;
    const std::size_t n_features = 2;
    std::vector<dType> data      = {
        0.0f, 0.0f, 0.1f, 0.0f, 0.0f, 0.1f, 0.1f, 0.1f,
        5.0f, 5.0f, 5.1f, 5.0f, 5.0f, 5.1f, 5.1f, 5.1f,
        20.0f, 20.0f,  // isolated: noise
    };

    // The samples-first entry point builds the grid or the tree itself and picks between them.
    auto dbscan = ffcl::DBSCAN<>();
    dbscan.set_options(ffcl::DBSCAN<>::Options().radius(1.0f).min_samples(2));

    const auto labels = dbscan.predict(ffcl::make_samples_view(data, n_features));
    for (std::size_t i = 0; i < labels.size(); ++i) std::cout << i << " -> " << labels[i] << '\n';
}
```

Label `0` is noise; the two blobs become clusters `1` and `2`.

`DBSCAN<>` converts the radius to the feature type and keeps it in that type's range: a radius above
the largest value becomes the largest, and a positive one below the smallest becomes the smallest, so
duplicate samples stay neighbours. A negative or non-finite radius throws `std::invalid_argument`.
`max_features` can be raised above 3; the grid then measures every feature, and refuses itself (the
tree takes over) once its cell neighbourhood would exceed 2^24 offsets, from 8 features on.
`DBSCAN<Indexer>` over a `KDTree` needs a tree over every sample of its samples view.
`DBSCAN<SparseGrid>` clusters at the radius the grid was built with, and its samples form throws when
the grid cannot be built; `dbscan::TreeDBSCAN`, which runs over any `radius_index`, refuses a grid
built for a narrower radius than its own. Each of these throws `std::invalid_argument`.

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

    auto       samples    = ffcl::make_samples_view(data, n_features);
    using IndexerType     = ffcl::datastruct::KDTree<std::span<std::size_t>, decltype(samples)>;
    auto indexer = IndexerType(std::span(indices), samples);

    auto hdbscan = ffcl::HDBSCAN<IndexerType>();
    hdbscan.set_options(typename ffcl::HDBSCAN<IndexerType>::Options()
                            .min_cluster_size(4)
                            .k_nearest_neighbors(2));

    const auto labels = hdbscan.predict(std::move(indexer));
    for (std::size_t i = 0; i < labels.size(); ++i) std::cout << i << " -> " << labels[i] << '\n';
}
```

Label `0` is noise, and the clusters are numbered `1`, `2`, ... in the order of their smallest sample
index; here the two blobs are `1` and `2`. The tree has to index every sample of its samples view,
because the hierarchy spans the whole dataset: a tree over some of the samples, or over none of them,
throws `std::invalid_argument`. An empty samples view gives no label.

The defaults are `k_nearest_neighbors(1)`, `min_cluster_size(5)`, `allow_single_cluster(true)` and
`return_leaf_nodes(false)`. They are not scikit-learn's: there `min_samples` defaults to
`min_cluster_size` and `allow_single_cluster` to false. With `k = 1` every core distance is 0, so the
hierarchy is plain single linkage, and data without a split worth keeping comes back as one cluster
rather than as noise. `k_nearest_neighbors(5).allow_single_cluster(false)` sets the reference defaults.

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
tree over every sample of its samples view: one over some or none of them throws
`std::invalid_argument`, and a view of fewer than two samples gives the empty tree. To build the tree of
a subset, copy its samples into a dataset of their own. `BoruvkasAlgorithm`'s own `k_nearest_neighbors`
defaults to 3, not to HDBSCAN's 1.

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

    auto   samples    = ffcl::make_samples_view(data, n_features);
    using IndexerType = ffcl::datastruct::KDTree<std::span<std::size_t>, decltype(samples)>;
    auto indexer      = IndexerType(std::span(indices), samples);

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
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <vector>

int main() {
    const std::size_t n_columns = 4;
    // Quantized millimetres, 3 rows of 4 columns, row-major, 0 meaning "no measurement". The two right
    // columns are three times farther than the two left ones: a range jump between two objects.
    std::vector<std::uint16_t> depth = { 1000, 1000, 3000, 3000,
                                         1000, 1000, 3000, 3000,
                                         1000, 1000, 3000, 3000 };

    // A uniform grid, angles in radians: 2 degrees of vertical and 4 of horizontal field of view, 1 degree
    // between rows and between columns, so 3 rows and 4 columns, the shape of the image.
    const double degree   = ffcl::datastruct::kPi / 180.0;
    auto         geometry = ffcl::datastruct::SensorGeometry(2.0 * degree, 4.0 * degree, degree);
    auto image = ffcl::datastruct::make_range_image_view(depth.begin(), depth.end(), n_columns, 0.001);

    // The label type is the third parameter; the geometry is the fourth and defaults to SensorGeometry.
    using SegmentationType = ffcl::RangeSegmentation<std::uint16_t, std::size_t, std::uint32_t>;
    auto segmentation      = SegmentationType(geometry, SegmentationType::Options().angle_threshold(45.0 * degree));

    std::vector<std::uint32_t> labels(depth.size());
    const auto n_clusters = segmentation.predict(image, labels);
    std::cout << n_clusters << " clusters\n";
}
```

It prints `2 clusters`: neighbouring pixels at the same range link, and the jump from 1 m to 3 m
between the second and the third column does not.

The four `predict` overloads cover a full frame, a masked frame, a caller-owned label buffer and a
caller-owned buffer plus mask. The image and the label buffer must have the geometry's shape,
otherwise `predict` throws `std::invalid_argument`. A value of 0 in a quantized buffer is "no
measurement" and never joins a cluster; in a floating point buffer so is any value that is not
positive and finite (0, negative, NaN, infinities). `range_limits(min, max)` is in metres and keeps
both limits: a floating point value is compared in metres, a quantized one in its own unit, so a pixel
whose value lies exactly on a limit is kept whatever the scale's rounding. The fields of `Options` can be
set directly too; `angle_threshold_` takes effect like `angle_threshold()`, because the sine the link
table needs is derived again when the options are applied. `set_options` checks the options and builds
the new link table before it changes anything, so when it throws the segmentation keeps its old options.
On a geometry whose columns wrap (a full 360° `SensorGeometry`), twice the stencil reach has to be
smaller than the column count; columns that do not wrap take any reach up to the stencil's maximum.
The segmentation is a few raster passes over the image with a union-find, so it grows with the pixel
count.

**One object per thread.** `predict` keeps its per-component scratch (one size and one label per
connected component) as members and reuses it between frames, so it only grows when a frame has more
components than any frame before it. That makes `predict` `const` but not thread-safe: give each
thread, or each camera callback, its own `RangeSegmentation`.

## Where the results are

- [`benchmark/README.md`](benchmark/README.md) - FFCL's own numbers on the generated datasets, at 1, 2,
  3, 4 and 10 features.
- [`benchmark_references/README.md`](benchmark_references/README.md) - the multi-dimension matrix
  against the other libraries FFCL is compared with.

Each file is regenerated from the raw JSON by the script next to it, so it records the machine and
the exact settings of the run it describes.

## Accuracy and precision

FFCL is templated on the value type and defaults to `float`. There is **no precision guarantee**, and
the only tolerance is KMedoids' (below): every other comparison is exact in the type you instantiate,
and nothing more.

- Distances are computed in the feature type. For `float` features a squared Euclidean distance is a
  `float` sum (folded with `std::fma` for two to four features); for `double` features it is a `double`
  sum.
- DBSCAN's neighbour test is `squared_distance < radius * radius`. The radius is squared in `double`, where
  a `float` radius and a `float` squared distance are both exact, so the test agrees with
  `distance < radius` - but a sample whose true distance is `eps ± 1 ulp` can still land on either
  side of it.
- FasterPAM and FasterMSC sum their swap gains in `double` (or wider) and apply a swap only when its
  gain exceeds a bound on the rounding of that sum. A tie between two sets of medoids is therefore never
  taken for an improvement, so the passes cannot swap back and forth and every fit ends at a swap-local
  optimum. No sample is ever a medoid twice, even among duplicate samples.
- HDBSCAN's core distance is the k-th neighbour distance from the same kernel. A sample near the
  core-distance boundary changes the mutual-reachability weights of its edges and can change the whole
  hierarchy.

What that means in practice:

- A point at `eps ± 1 ulp` may be core, border or noise depending on rounding. The same holds at the
  core-distance boundary in HDBSCAN.
- `float` and `double` can produce *different partitions* on the same data, not merely different
  distances. So can a compiler or flag change, because the summation order is not fixed across builds.
- Nothing here is guaranteed to be bit-reproducible across builds or architectures. Without
  `Options().seed(s)`, KMeans' and KMedoids' random starts are not reproducible even across runs: the
  engine is seeded from `std::random_device`, so the label numbers of the two examples above, and the medoid picked among
  samples at equal loss, change from one run to the next while the partition stays the same.

Practical advice: when the epsilon margin is thin; points deliberately placed near the boundary, or
`eps` chosen from a k-distance plot where the knee is flat; use `double`. When the clusters are well
separated relative to `eps`, `float` is fine and halves the memory traffic.

## Non-finite input

Depth images, stereo disparity maps and some lidar drivers produce NaN at invalid pixels and infinite
coordinates at saturated ones. FFCL does **not** treat those as data: **filtering non-finite samples is
the caller's responsibility.** With `FFCL_VALIDATE_INPUT` on (the default) the entry points below check
the coordinates once, when the data arrives, and throw `std::invalid_argument` with a message that names
the contract:

- the `KDTree` constructor, which every tree-based path goes through (HDBSCAN, the MST, `DBSCAN<KDTree>`);
- `DBSCAN<>::predict(samples)` and `DBSCAN<Indexer>::predict(samples, options)`, before the grid or the
  tree is built;
- `KMeans::fit`, `forward` and `predict`, and, at `fit`, the initial centroids given to the constructor
  or returned by the initializer;
- `KMedoids::fit`, `forward` and `predict` on a samples view, and the `PairwiseDistanceMatrix`
  constructor;
- `silhouette()`;
- every k-NN and radius query of a traverser, on the query point.

A `SparseGrid` the caller builds and passes to `DBSCAN<Grid>::predict(grid)` is not checked. The range
segmentation does not throw on non-finite values: it reads them as pixels without a measurement.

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
loop never merges a component. With the check off, `make_tree` and `make_tree_2` stop at the first step
that merges nothing (or after `n_samples` steps) and throw `std::runtime_error` ("Boruvka did not
converge; the samples are not finite or their squared distances overflow the feature type") instead of
looping forever.

The shape and range checks do not depend on `FFCL_VALIDATE_INPUT`; they also throw
`std::invalid_argument`:

- `make_samples_view` on a buffer that is not whole rows (see
  [Add it to your own project](#add-it-to-your-own-project));
- `KMeans` and `KMedoids` fits on samples without a feature, and their `predict` / `forward` on another
  feature count than the fit; KMedoids' `predict` / `forward` also on a `PairwiseDistanceMatrix`, or on
  samples without fitted coordinates, that does not hold every medoid;
- `silhouette()` unless there is one label per sample and every label is in `[0, n_samples]`;
- DBSCAN, HDBSCAN and the MST over a KD-tree that does not index every sample of its view, and
  `dbscan::TreeDBSCAN` over a grid built for a narrower radius than its own (a grid's `radius_search`
  refuses a wider radius too);
- a traverser query with another feature count than the tree. With `FFCL_VALIDATE_INPUT` on, an
  integral query whose squared Manhattan distance to the samples would overflow the feature type is
  refused as well.

## Sanitizers

`-DFFCL_SANITIZE=address,undefined` adds `-fsanitize=address,undefined -fno-omit-frame-pointer
-fno-sanitize-recover=all -g` to the library, the tests and the benchmark. `-fno-sanitize-recover=all`
turns a UBSan report into an abort, so a finding fails a test instead of scrolling past in the log.

```sh
CXX=g++-16 cmake -B test/build-asan -DMODE=gtest -DCMAKE_BUILD_TYPE=Release -DFFCL_SANITIZE=address,undefined .
cmake --build test/build-asan -j
ASAN_OPTIONS=detect_leaks=1 ctest --test-dir test/build-asan --output-on-failure
```

Run on 2026-12-14 from a fresh clone with g++ 16.0 and clang 21.1 (ASan, UBSan and LeakSanitizer,
the block above with `CXX` set to each): all 63 test targets pass clean. An earlier run on 2026-12-07,
which also covered g++ 11.4 and a benchmark smoke path (every algorithm at n = 1 000, 2-D, one and six
threads), found two defects, both fixed and neither suppressed:

| finding | where | fix |
| --- | --- | --- |
| LeakSanitizer: 10 752 bytes leaked, one block per query | `SmallVector`, on the C++17 line; this branch had already dropped the class, and its search buffers keep their results in `std::vector` | the destructor called `clear()`, which only resets the size, so a vector that had spilled to the heap never freed its block. The destructor and the move assignment now release it. Every DBSCAN query with more than 16 neighbours leaked before this. |
| AddressSanitizer: heap-buffer-overflow, 4-byte read past a 12-byte allocation | `translate_right_range_to_origin` | the feature count was taken from the right range, so the subtraction read past the end of the origin as soon as the right range held more than one sample. The origin is now indexed modulo its own length. |

No false positives needed suppressing. The `-fno-sanitize-recover=all` flag is what makes the run
meaningful: without it UBSan prints and continues.

## Fuzzing

`fuzz/FuzzClustering.cpp` is a libFuzzer target over the clustering entry points. It is opt-in and
clang-only, so a normal build never pays for it:

```sh
cmake -B fuzz/build -DFFCL_FUZZ=ON -DCMAKE_CXX_COMPILER=clang++-21 .
cmake --build fuzz/build -j
mkdir -p fuzz/corpus   # libFuzzer exits if a corpus directory is missing
./fuzz/build/ffcl_fuzz_clustering -max_total_time=300 fuzz/corpus fuzz/seeds
```

The input is a small structured record rather than raw bytes; sample count, feature count,
coordinates with reserved values for NaN and ±Inf, `eps`, `min_samples`, `k` - so the degenerate cases
are reached on purpose. It asserts only the invariants that must hold for any accepted input: a label
per sample, every label in range, at most `n` clusters, and the DBSCAN connectivity guarantee that two
core points within `eps` of each other carry the same label. `fuzz/seeds` holds ten hand-written seeds;
`fuzz/corpus` is where a run accumulates coverage and is gitignored.

A seven-minute run (1 274 180 executions, 978 corpus entries, `-timeout=15`) found no crash, no hang
and no invariant violation. The bugs the fuzzer would have caught; the empty-input `KMeans` segfault
and the `HDBSCAN` hang on NaN; were found first by the degenerate-input tests and are fixed.

## Continuous integration

`.github/workflows/ci.yml` runs the audit matrix on every push and pull request.

| job | what it runs |
| --- | --- |
| `linux` (6) | g++ 16, clang 21 + libstdc++, clang 21 + libc++, each Release and Debug: configure, build, `ctest` |
| `cxx26` | g++ 16 with `-DFFCL_CXX_STANDARD=26`, tests |
| `build-types` | `scripts/check-build-types.sh`: all four build types, with the per-type flag check |
| `sanitizers` | ASan + UBSan with `THREADS_ENABLED=true`, `ASAN_OPTIONS=detect_leaks=1` |
| `install` | `scripts/check-install.sh`: install to a prefix, build and run a `find_package` consumer |
| `fuzz` | a 60-second libFuzzer smoke run from `fuzz/seeds` |
| `format` | `clang-format-23 --dry-run --Werror` over every tracked source |
| `macos` (2) | the Xcode clang with libc++ on arm64, Release and Debug, tests |
| `windows` | MSVC, the library only |

**The Linux jobs run in an `ubuntu:26.04` container.** No GitHub runner ships g++ 16 or clang 21, and
26.04's own toolchain is exactly that pair, so the packages come from the distribution. Building GCC 16
from source would add roughly forty minutes per job and pin the workflow to a build script instead of a
compiler. `clang-format-23` is the one package Ubuntu does not carry, so the format job adds the
apt.llvm.org repository.

**The build directories are cached**, keyed on a hash of the sources: the googletest download and the
object files survive between runs, and a push that touches one header rebuilds incrementally.

**macOS is the aarch64 correctness run.** `macos-latest` is arm64, and the Xcode clang with libc++ is a
second standard library and a second architecture over the same tests. It needs `brew install libomp`,
because Apple's clang has no OpenMP runtime of its own.

**Windows builds the library only**, with MSVC, and is allowed to fail while that support is new. The
unit tests and the benchmark are g++-oriented and the flag spellings differ (`/W4 /WX` against `-Wall
-Wextra -Werror`, `/std:c++latest` against `-std=c++23`, `/Od /Zi` against `-O0 -g -pg`); `CMakeLists.txt`
branches on `MSVC` for those. What the job proves is that the headers compile and the target links.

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
`-DFFCL_OPTIMIZATION_FLAGS=-Ofast` that regression test is the only unit test that fails, by design, with
g++ 16 (with and without `THREADS_ENABLED`) and with g++ 11.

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
more to you than NaN semantics, `-DFFCL_OPTIMIZATION_FLAGS=-Ofast` still builds with it under g++
(not under clang 21, which deprecates `-Ofast`; the project's `-Werror` makes that warning fatal); but
then filter non-finite samples yourself: the bit-level check survives, yet the arithmetic around it no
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
PUBLIC: the `include/` directory, C++23, OpenMP, `THREADS_ENABLED`, `VERBOSE` and
`FFCL_VALIDATE_INPUT`. A consumer that links `ffcl` gets the same switches the library was configured
with, whether it came from `add_subdirectory`, FetchContent or `find_package`. A consumer that copies
headers instead has to define them itself.

`FFCL_VALIDATE_INPUT`. A consumer that links `ffcl::ffcl` (with `add_subdirectory`, FetchContent or
`find_package` on an installed copy) gets the same switches the library was configured with; a consumer
that copies the headers has to define them itself.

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
git switch main       && git tag -a v0.1.0        -m "C++17 line, v0.1.0"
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
- **Not benchmarked at robotics sizes.** Everything published is at most n = 10 000. A lidar sweep or a
  downsampled stereo cloud is 50 000 to 500 000 samples.
- **x86 only.** No aarch64 numbers (Jetson, Graviton) and no NEON tuning.
- **aarch64 has no benchmark numbers.** CI runs the tests on arm64 macOS, but nothing here is measured
  there. Windows is a compile check only. clang older than 21, g++ 12 to 14 on this branch, and CMake
  versions other than 3.22 and 4.2 are untested. The benchmark numbers in this README predate the audit
  fixes.

## Requirements and caveats

- **C++23 and g++ 16 or later**, for `<mdspan>`. `common/Mdspan.hpp` falls back to a local
  implementation when the standard library has no such header, which is what lets the header set build
  on an older libstdc++; the compiler itself still has to accept C++23.
- No dependencies other than the `rapidjson` used for tree serialization, which CMake fetches and an
  install puts under `include/ffcl/third_party/rapidjson`.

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
- **aarch64 is untested.** So are clang older than 21, g++ 12 to 15 on this branch, and Windows and
  macOS. The benchmark numbers in this README predate the audit fixes.
- **`RangeSegmentation` allocates per frame.** Every `predict` allocates two vectors with one entry per
  connected component (the component sizes, grown without a reserve, and the label of each component);
  nothing is cached across frames. A label type other than `std::uint32_t` adds a full-image scratch
  buffer per call, and the two overloads without a caller buffer return a new full-image label vector.

## Requirements and caveats

- **C++23**, tested with g++ 16 and clang++ 21 (libstdc++ or libc++). `std::mdspan` first ships with
  libstdc++ 16; `common/Mdspan.hpp` falls back to a local implementation when the standard library has
  no `<mdspan>`, which is what lets the header set build on an older libstdc++. The library spells the
  type `ffcl::mdspan` (with `ffcl::extents`, `ffcl::dextents`, `ffcl::layout_right`, `ffcl::layout_left`
  and `ffcl::default_accessor`): with a standard `<mdspan>` these are the standard types under a second
  name, so `std::mdspan` code keeps working; without one they are the fallback, which is declared in
  `namespace ffcl` because a program may not add to `namespace std`. Code that must build on both should
  use the `ffcl::` names. The compiler itself still
  has to accept `-std=c++23`: g++ 11.4 builds the library, the nine README examples (with and without
  OpenMP, `-Wall -Wextra -Werror -Wundef`) and every test target, which pass. `MdspanTest` skips its
  two-index checks there: g++ 11 has no multidimensional subscript, so it reads `view[i, j]` as a comma
  expression.
- No dependencies other than `rapidjson`, header-only and used for tree serialization. It is not
  vendored: CMake fetches a pinned commit at configure time, and a build without CMake adds its
  `include/` directory to the include path (see [Add it to your own project](#add-it-to-your-own-project)).
- **OpenMP** is linked by the CMake target; the headers only use it with `-DTHREADS_ENABLED=true`.
- Release builds use `-O3` and keep IEEE floating-point semantics. `-DFFCL_NATIVE_ARCH=ON` adds
  `-march=native`; see [Compiler flags and deployment](#compiler-flags-and-deployment).
- **Non-finite samples are rejected**, not clustered, with `FFCL_VALIDATE_INPUT` on. See
  [Non-finite input](#non-finite-input) for the entry points that check.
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
- `DBSCAN<Indexer>::predict` takes the indexer by rvalue reference and consumes it. `HDBSCAN::predict`
  and `BoruvkasAlgorithm::make_tree` / `make_tree_2` take a forwarding reference: an rvalue is moved into
  the traverser, an lvalue is copied (a `KDTree` copy shares the nodes of the original) and stays usable.
