# FFCL
**FFCL** is a header-only C++23 clustering library built with robotics in mind, tuned for the 2- and
3-dimensional data that point clouds and laser scans produce, and correct and fast up to 4 dimensions.

This branch, `ffcl-gcc16`, is FFCL rewritten for **g++ 16**: `std::mdspan` datasets instead of iterator
pairs, a concept on every template parameter, `Box`es of `Segment`s instead of the AABB family, `Utils`
split into `math/{Arithmetic,Comparison,Infinity}`, and a range-image front end.
[`main`](https://github.com/Palinody/FFCL/tree/main) stays on C++17 for older compilers.

It covers the whole path from a spatial index to labels: a KD-tree with pluggable axis-selection and
splitting policies, k-NN and radius search with pruning buffers, DBSCAN, HDBSCAN, KMeans, KMedoids, a
Borůvka MST over mutual reachability, the silhouette method, and range-image segmentation. It is
compared against the reference implementations in
[`benchmark_references/README.md`](benchmark_references/README.md), with the exact settings.
## What it provides

| Component | What you get |
| --- | --- |
| Samples view | `SamplesView<T, NSamples, NFeatures>`, a rank-2 row-major `std::mdspan` over your buffer; `make_samples_view` builds one from any contiguous range, either extent fixed at compile time. |
| KD-tree | `datastruct::KDTree` over a `std::span` index array, reordered in place; samples are never copied. Axis selection `HighestVarianceBuild` (default), `MaximumSpreadBuild`, `CycleThroughAxesBuild`; splitting `QuickselectMedianRange` (default), `MidpointRange`. Both are replaceable policy classes; nodes keep tight `Box` bounds. |
| Search | `search::Searcher` over an indexer: k-NN, radius and dual-tree edge queries. Buffers (`Unsorted`, `WithMemory`, `WithUnionFind`, `EdgesBuffer`) carry the bound and pruning rule over a `StaticBuffer` base. |
| DBSCAN | Grid-accelerated for up to 3 features, tree traversal above that; the grid path is discarded at compile time when a static feature count exceeds 3. |
| HDBSCAN | Borůvka MST over mutual reachability → single linkage tree → condensed tree → flat labels. |
| KMeans / KMedoids | `Lloyd`, `Hamerly` (default), k-means++; `FasterPAM` (default), `FasterMSC`, `pam::build`. |
| MST / Silhouette | `BoruvkasAlgorithm::make_tree` (single-tree) and `make_tree_2` (dual-tree); per-sample silhouette scores and their mean. |
| Range images | `SensorGeometry`, `PinholeGeometry`, `RangeImageView` / `RangeMaskView`, `PixelStencil` / `PixelNeighbourhood`, `RangeSegmentation`. |
| Containers and bounds | `UnionFind`, `ConcurrentUnionFind`, `PairwiseDistanceMatrix`, `SparseGrid`, `CellStencil`; `Box` / `BoxView`, `Segment`, `Ball`, `UnboundedBall` behind one `query_bound` concept. |
## Architecture
```mermaid
flowchart TB
    subgraph ALGO["ffcl"]
        DB["DBSCAN"]; HDB["HDBSCAN"]; KM["KMeans"]; KMD["KMedoids"]; RS["RangeSegmentation"]
    end
    subgraph SEARCH["ffcl::search"]
        SEA["Searcher"]; TT["TreeTraverser"]; BUF["buffers: Unsorted, WithMemory, WithUnionFind, EdgesBuffer"]
    end
    subgraph DATA["ffcl::datastruct"]
        KDT["KDTree · KDNode"]; POL["policies"]; BND["Box · Segment · Ball"]
        GR["MST · Boruvka"]; CT["cluster trees"]; CNT["UnionFind · PairwiseDistanceMatrix · SparseGrid"]
        RI["SensorGeometry · RangeImageView · PixelStencil"]
    end
    subgraph COMMON["ffcl::common"]
        MATH["math/: Arithmetic · Comparison · Infinity · distances · silhouette"]
        UTIL["Views · Mdspan · Constraints · Timer · Parallel"]
    end
    ALGO --> SEARCH
    SEARCH --> DATA
    DATA --> COMMON
    HDB --> GR
    HDB --> CT
    RS --> RI
```
## The mdspan interface
A dataset is a rank-2 `std::mdspan` with `std::layout_right` over plain memory. The sample count and the
feature count can each be a compile-time constant or left to run time:

| Configuration | View | What is static |
| --- | --- | --- |
| dynamic | `SamplesView<float>` | nothing |
| static features | `SamplesView<float, dynamic_extent, 3>` | the feature count |
| fully static | `SamplesView<float, 10000, 3>` | both counts |

A static feature count reaches every distance: a row is then a `std::span<const float, 3>` and the
kernels unroll on its extent. `-DFFCL_BENCH_EXTENTS=dynamic|static_features|static` picks the configuration. Measured single-threaded on
10 000 samples, summed over seven datasets at 2, 3 and 4 features, ms:

| workload | C++17 baseline | dynamic | static features | fully static |
| --- | --- | --- | --- | --- |
| build | 13.0 | 14.4 | 12.8 (−1.5%) | 12.9 |
| kNN | 10.9 | 11.1 | 10.4 (−4.6%) | 10.5 |
| DBSCAN | 97.5 | 103.4 | 97.4 (−0.1%) | 96.9 |
| MST single | 3 229 | 2 893 | 2 315 (−28.3%) | 2 208 (−31.6%) |
| MST dual | 925 | 872 | 807 (−12.8%) | 766 (−17.2%) |
| HDBSCAN | 912 | 910 | 805 (−11.7%) | 764 (−16.2%) |

The static-features configuration beats the C++17 iterator baseline on every row; the single-tree MST gains most, because
its Borůvka step is a k-NN-shaped query per sample per round. Fully static adds up to 4 points more on
the MST and HDBSCAN rows, but only works at exactly the sample count it was compiled for. Dynamic extents cost 6 to 25% against static
features (build +12.5%, kNN +6.7%, DBSCAN +6.2%, MST single +25.0%, MST dual +8.1%, HDBSCAN +13.0%).

The **mixed** configuration — static features with a run-time sample count — is safe here: an earlier
report warned it made the build 60% slower, that did not reproduce, and static features builds 11%
*faster* than dynamic (12.8 against 14.4 ms).
## Concepts
Every public class and entry point names the concept its data must satisfy, so an unsupported type or
shape fails where you instantiate it, with the concept's name in the error. `common/Views.hpp` and
`common/Constraints.hpp` define `samples_view`, `tree_samples_view`, `floating_samples_view`,
`indices_span`, `mutable_indices_span`, `features_span`, `feature_value`, `sample_index`,
`cluster_label`, `query_bound`, `search_buffer` and their variants.

The shape rules are part of the concept: a column-major (`std::layout_left`) or rank-3 view is rejected
at the call site, and a static feature count above 3 discards DBSCAN's grid path at compile time, so the
grid is never instantiated. The tree takes floating or signed integral features (the routing compares
`|query - cut|`, which wraps for unsigned types); clustering takes floating only.
## Range images
A range image is not a dataset: both axes are spatial and a pixel's value is a distance along its ray.
The two are separate types, so a depth image cannot be clustered as `n_rows` samples of `n_columns`
features by mistake.

- **`SensorGeometry`**: one elevation per row, one angular resolution for the columns. The table
  constructor takes the elevations directly, so unevenly spaced laser rings work as well as a uniform
  grid; `full_turn` wraps the columns, so an object across the seam stays whole.
- **`PinholeGeometry`**: a depth camera (stereo, time of flight) from its intrinsics `fx, fy, cx, cy`. Its
  values are the depth along the optical axis by default (`Measure::axial_depth`), turned into ranges along
  the rays per pixel; `Measure::range` takes ranges as they are. Both geometries satisfy the
  `range_geometry` concept that `RangeSegmentation` is templated on.
- **`RangeImageView`**: a non-owning rank-2 view. Floating point values are metres (or any unit with
  `scale`); NaN, infinities and values `<= 0` mean "no measurement". Quantized unsigned integers work too
  — a 16-bit millimetre image with `scale = 0.001`, `0` meaning none. **`RangeMaskView`** carries a
  per-pixel class id beside it.
- **`RangeSegmentation`** is the Bogoslavskyi–Stachniss angle test: neighbouring pixels whose rays are
  `alpha` apart belong to one object when the angle `beta` between the farther ray and the segment joining
  them exceeds `theta`. `beta` depends on the ratio of the ranges, so one `theta` works near and far.
  Clusters are the connected components, found with a raster union-find in linear time. Ground removal is
  not part of it.

```cpp
// #include <ffcl/range_segmentation.hpp>
constexpr double kDegree = ffcl::datastruct::kPi / 180.0;
const auto geometry = ffcl::datastruct::SensorGeometry(10.0 * kDegree, 20.0 * kDegree, 1.0 * kDegree);
// two walls: 5 m on the left half of the patch, 12 m on the right half
auto ranges = std::vector<float>(geometry.n_pixels());
for (std::size_t i = 0; i < ranges.size(); ++i)
    ranges[i] = (i % geometry.n_columns()) < geometry.n_columns() / 2 ? 5.0f : 12.0f;
const auto image =
    ffcl::datastruct::RangeImageView<float>(ranges.begin(), ranges.end(), geometry.n_columns());
auto segmentation = ffcl::RangeSegmentation<float>(geometry);
segmentation.set_options(ffcl::RangeSegmentation<float>::Options().angle_threshold(10.0 * kDegree));
const auto labels = segmentation.predict(image);   // one label per pixel, 0 unlabelled
```

A depth camera's 16-bit millimetre image goes through `PinholeRangeSegmentation`, the same algorithm
with a `PinholeGeometry`:

```cpp
// #include <ffcl/range_segmentation.hpp>
const auto camera = ffcl::datastruct::PinholeGeometry({600.0, 600.0, 320.0, 240.0}, 480, 640);
auto depth = std::vector<std::uint16_t>(camera.n_pixels(), 1500);   // a wall 1.5 m away, 0 = none
const auto image =
    ffcl::datastruct::RangeImageView<std::uint16_t>(depth.begin(), depth.end(), camera.n_columns(), 0.001);
const auto segmentation = ffcl::PinholeRangeSegmentation<std::uint16_t>(camera);
const auto labels = segmentation.predict(image);
```

The stencil is 4- or 8-connected with an optional `reach`; `min_cluster_size`, `max_cluster_size` and
`range_limits` filter the result (on the image's own values: the depth, for a depth camera), and with a
mask `same_class_only` keeps two classes from linking. The link table is computed once per geometry (one
entry per row on a spherical grid, one per pixel on a pinhole camera, whose angles change across the
image), so a reused `RangeSegmentation` allocates nothing per frame;
`predict(image, std::span(labels))` writes into your buffer of exactly one label per pixel (its size is
checked) and returns the cluster count.
## Building
The root `CMakeLists.txt` drives every build through `-DMODE`; only the reference suite is a separate
project.

```sh
cmake -B build . && cmake --build build -j                        # library -> build/libffcl.so
CXX=clang++ cmake -B build-clang . && cmake --build build-clang -j # the same library with clang
cmake -B test/build -DMODE=gtest . && cmake --build test/build -j # unit tests
ctest --test-dir test/build
cmake -B benchmark/build -DMODE=benchmark -DTHREADS_ENABLED=true . && cmake --build benchmark/build -j
./benchmark/scripts/run_cells.sh benchmark/build        # one cell file per key
python3 benchmark/scripts/make_tables.py               # -> benchmark/README.md
cmake -S benchmark_references -B benchmark_references/build && cmake --build benchmark_references/build -j
./benchmark_references/scripts/run_cells.sh benchmark_references/build
python3 benchmark_references/scripts/make_tables.py    # -> benchmark_references/README.md
./scripts/check-build-types.sh                         # all four build types, with a flag check
```

The library builds with g++ and clang++; the unit tests and the benchmark with g++ only (CMake stops
with a message otherwise). FFCL is header-only, so the library build also compiles `src/CompileCheck.cpp`,
which uses every algorithm once (float and double, dynamic and static extents, both range geometries)
and is linked into nothing: a clean build is a real check of the headers with that compiler. rapidjson,
the only dependency of the headers (the trees serialise to JSON), is header-only as well; CMake fetches it
at a pinned commit, or takes a checkout from `-DFETCHCONTENT_SOURCE_DIR_RAPIDJSON=<path>` offline.

Options: `-DTHREADS_ENABLED=true` parallelises the independent loops with OpenMP, `-DVERBOSE=true`
prints per-stage timings, `-DFFCL_NATIVE_ARCH=ON` adds `-march=native`,
`-DFFCL_SANITIZE=address,undefined` builds with the sanitizers (see [Sanitizers](#sanitizers)). `python3 benchmark/scripts/MakeClusteringDatasets.py` generates the datasets;
the reference suite needs the gitignored libraries under `benchmark_references/`, which
`benchmark_references/scripts/install_references.sh` fetches and builds.
## Add it to your own project
FFCL is header-only: clone it, point the compiler at `include/` and at rapidjson's `include/` (also
header-only), and there is nothing to build or link.

```sh
git clone <repo> ffcl
git clone https://github.com/Tencent/rapidjson.git
g++-16 -std=c++23 -O3 -Iffcl/include -isystem rapidjson/include my_program.cpp
clang++ -std=c++23 -O3 -Iffcl/include -isystem rapidjson/include my_program.cpp
```

The two include paths are the whole integration; `src/ffcl.cpp` only gives the shared-library target a
translation unit. Add `-fopenmp -DTHREADS_ENABLED=true` for the OpenMP loops. Do not add `-Ofast` or
`-ffast-math`: they turn off IEEE NaN semantics, which the library relies on (see
[Compiler flags and deployment](#compiler-flags-and-deployment)). Your samples need not live
in a `std::vector` — anything contiguous works, so a buffer you already own is viewed as it is:

```cpp
float*            points     = sensor_buffer;   // x0 y0 z0 x1 y1 z1 ... row-major
const std::size_t n_samples  = sensor_count;
const std::size_t n_features = 3;
auto samples = ffcl::SamplesView<const float>(points, n_samples, n_features);  // nothing copied
auto indices = std::vector<std::size_t>(n_samples);
std::iota(indices.begin(), indices.end(), std::size_t{0});
auto indexer = ffcl::datastruct::KDTree(std::span{indices}, samples);
```

The tree reorders `indices` and reads `samples` through the view, as do the algorithms that take samples
without an indexer. `<ffcl.hpp>` pulls in the clustering algorithms; each part also has an umbrella
(`<ffcl/kmeans.hpp>`, `<ffcl/dbscan.hpp>`, `<ffcl/hdbscan.hpp>`, `<ffcl/search.hpp>`,
`<ffcl/datastruct.hpp>`, `<ffcl/common.hpp>`), and range images have `<ffcl/range_image.hpp>` and
`<ffcl/range_segmentation.hpp>`. Each example is a fragment of `main` naming the FFCL headers it needs in
its first comment (standard headers are assumed); all were compiled with `g++-16 -std=c++23` and run.
### KMeans
`Lloyd`, `Hamerly` (the default, and the faster of the two) and k-means++ initialisation.

```cpp
// #include <ffcl/kmeans.hpp>
std::vector<float> data = { 0.0f, 0.0f, 0.1f, 0.0f, 5.0f, 5.0f, 5.1f, 5.0f };
const auto samples = ffcl::make_samples_view<2>(data);  // feature count fixed at compile time
auto kmeans = ffcl::KMeans<float>(2);
kmeans.fit<ffcl::Lloyd>(samples);                       // k-means++ seeding, then Lloyd
const auto labels = kmeans.predict(samples);            // one label per sample
```

Swap `ffcl::Lloyd` for `ffcl::Hamerly`: same result, fewer distance computations per iteration.
### KMedoids
Medoids are real samples rather than means, which makes the result robust to outliers — usually what you
want on a laser scan.

```cpp
// #include <ffcl/kmedoids.hpp>
std::vector<float> data = { 0.0f, 0.0f, 0.1f, 0.0f, 5.0f, 5.0f, 5.1f, 5.0f, 9.0f, 0.0f };
const auto samples = ffcl::make_samples_view<2>(data);
auto kmedoids = ffcl::KMedoids<float>(2);
const auto medoids = kmedoids.fit<ffcl::FasterPAM>(samples);  // real samples, not means
const auto labels  = kmedoids.predict(samples);
```
### Choosing the number of clusters
KMeans and KMedoids need `n_clusters` / `n_medoids` up front. Sweep the candidates and keep the highest
mean silhouette (`silhouette()` gives a per-sample score in `[-1, 1]`, `get_average_silhouette()` reduces
it). It is O(n²) and favours convex clusters — not what DBSCAN or HDBSCAN are for.

```cpp
// #include <ffcl/kmeans.hpp>, <ffcl/common/math/heuristics/SilhouetteMethod.hpp>
std::vector<float> data = { 0.0f, 0.0f, 0.1f, 0.0f, 0.0f, 0.1f, 0.1f, 0.1f,
                            5.0f, 5.0f, 5.1f, 5.0f, 5.0f, 5.1f, 5.1f, 5.1f,
                            9.0f, 9.0f, 9.1f, 9.0f, 9.0f, 9.1f, 9.1f, 9.1f };
const auto samples = ffcl::make_samples_view<2>(data);
std::size_t best_k = 0;
double      best   = -2.0;
for (std::size_t k = 2; k <= 5; ++k) {
    auto kmeans = ffcl::KMeans<float>(k);
    kmeans.fit(samples);
    const auto scores = ffcl::common::math::heuristics::silhouette(samples, kmeans.predict(samples));
    const auto score  = ffcl::common::math::heuristics::get_average_silhouette(scores);
    if (score > best) { best = score; best_k = k; }
}
```
### DBSCAN
Grid-accelerated up to 3 features, tree traversal above that, decided at compile time for a static
feature count. `min_samples` **excludes** the sample itself, unlike HDBSCAN's `k`. `predict(samples)` builds
the tree only when needed; `predict(std::move(indexer))` runs on your tree.

```cpp
// #include <ffcl/dbscan.hpp>, <ffcl/datastruct/tree/kdtree/KDTree.hpp>
std::vector<float> data = { 0.0f, 0.0f, 0.1f, 0.0f, 5.0f, 5.0f, 5.1f, 5.0f, 20.0f, 20.0f };
const auto samples = ffcl::make_samples_view<2>(data);
using Samples = std::remove_cvref_t<decltype(samples)>;
using Indexer = ffcl::datastruct::KDTree<std::span<std::size_t>, Samples>;
auto dbscan = ffcl::DBSCAN<Indexer>();
dbscan.set_options(ffcl::DBSCAN<Indexer>::Options().radius(1.0f).min_samples(2));
const auto labels = dbscan.predict(samples);   // 0 is noise; the blobs become 1 and 2
```
### HDBSCAN
No radius to choose: it builds a hierarchy and selects clusters by stability. `min_cluster_size` is the
main knob and `k_nearest_neighbors` sets the core distance.

```cpp
// #include <ffcl/hdbscan.hpp>, <ffcl/datastruct/tree/kdtree/KDTree.hpp>
std::vector<float> data = { 0.0f, 0.0f, 0.1f, 0.0f, 0.0f, 0.1f, 0.1f, 0.1f,
                            5.0f, 5.0f, 5.1f, 5.0f, 5.0f, 5.1f, 5.1f, 5.1f };
const auto samples = ffcl::make_samples_view<2>(data);
auto indices = std::vector<std::size_t>(ffcl::n_samples(samples));
std::iota(indices.begin(), indices.end(), std::size_t{0});
auto indexer = ffcl::datastruct::KDTree(std::span{indices}, samples);
auto hdbscan = ffcl::HDBSCAN<decltype(indexer)>();
hdbscan.set_options(ffcl::HDBSCAN<decltype(indexer)>::Options().min_cluster_size(4).k_nearest_neighbors(2));
const auto labels = hdbscan.predict(std::move(indexer));
```
### Minimum spanning tree
`make_tree` is the single-tree Borůvka step, `make_tree_2` the dual-tree one — both over mutual
reachability, both exact. The dual tree is several times faster and is what HDBSCAN uses.

```cpp
// #include <ffcl/datastruct/graph/spanning_tree/BoruvkasAlgorithm.hpp>, <ffcl/datastruct/tree/kdtree/KDTree.hpp>
std::vector<float> data = { 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 1.0f, 5.0f, 5.0f, 6.0f, 5.0f };
const auto samples = ffcl::make_samples_view<2>(data);
auto indices = std::vector<std::size_t>(ffcl::n_samples(samples));
std::iota(indices.begin(), indices.end(), std::size_t{0});
auto indexer = ffcl::datastruct::KDTree(std::span{indices}, samples);
auto boruvka = ffcl::BoruvkasAlgorithm<decltype(indexer)>();
boruvka.set_options(ffcl::BoruvkasAlgorithm<decltype(indexer)>::Options().k_nearest_neighbors(3));
const auto mst = boruvka.make_tree_2(std::move(indexer));   // {u, v, weight} edges
```
## Scaling
The matrix is 5 dimensions × 3 sample counts × 2 thread counts × 3 k, seven datasets per cell. It was
measured on the C++17 `main` lineage built with g++ 16, not this C++23 branch, so it describes the library
before the rewrite. The machine was shared: the 200 000-sample single-thread rows carry roughly 1.5×
inflation, and **every 6-thread speedup on a 200 000-sample row is an upper bound**.

| Workload | Thread scaling, 1 → 6 | Where it stops |
| --- | --- | --- |
| kNN | 3.8–5.5× | sublinear in n, but the feature axis is the cliff |
| KMeans | 3.8–5.2× | |
| KMedoids | 2.7–3.3× | keeps an n × n matrix, so 10 000 samples only |
| DBSCAN | 0.8–4.5× | grid path to 3 features only; 1-D is *slower* on 6 threads |
| MST single | 1.0–1.2× at 10k/50k | no parallel path |
| MST dual | 2.4–6.8× | |
| HDBSCAN | 2.1–11× | the 11× is a 200 000-sample cell, inflated (above) |
| tree build | 1.0× | entirely serial |

kNN is sublinear in n at every dimension (1-D: 0.29 → 0.37 → 0.53 ms from 10 000 to 200 000 samples),
but the feature axis is where it dies: 4 → 10 features is 33× at 10 000 samples, 57× at 50 000 and 132×
at 200 000; 1-D → 10-D at 200 000 is 453×. Everything downstream inherits it, because core distances are
k-NN queries. DBSCAN loses its grid above 3 features: 3 → 4 is 3.2× at 200 000 samples (171 → 544 ms),
and the grid itself already degrades 18× from 1-D to 3-D. k = 2 is the expensive end of the k axis — 1.05
to 1.58× the k = 10 time at one thread — because a smaller k starts Borůvka with more components.

The 1-D clustering cells have no label comparison against a reference yet; only the k-NN answers were
checked, and those matched a brute-force scan exactly. Full tables:
[`benchmark/README.md`](benchmark/README.md) and
[`benchmark_references/README.md`](benchmark_references/README.md), both regenerated from the per-cell
files under `benchmark/bin/results/cells/` and `benchmark_references/bin/results/cells/`.
## Accuracy and precision
FFCL is templated on the value type and defaults to `float`. There is **no tolerance and no precision
guarantee**: every comparison is exact in the type you instantiate, and nothing more.

- Distances are computed in the feature type. For `float` features a squared Euclidean distance is a
  `float` sum (folded with `std::fma` for one to four features); for `double` features it is a `double`
  sum.
- DBSCAN's core test is `squared_distance < radius * radius`. The radius is squared in `double`, where a
  `float` radius and a `float` squared distance are both exact, so the test agrees with
  `distance < radius` — but a sample whose true distance is `eps ± 1 ulp` can still land on either side.
- HDBSCAN's core distance is the k-th neighbour distance from the same kernel. A sample near the
  core-distance boundary changes the mutual-reachability weights of its edges and can change the whole
  hierarchy.

What that means in practice:

- A point at `eps ± 1 ulp` may be core, border or noise depending on rounding. The same holds at the
  core-distance boundary in HDBSCAN.
- `float` and `double` can produce *different partitions* on the same data, not merely different
  distances. So can a compiler or flag change, because the summation order is not fixed across builds.
- Nothing here is guaranteed to be bit-reproducible across builds or architectures.

Practical advice: when the epsilon margin is thin — points deliberately placed near the boundary, or
`eps` chosen from a k-distance plot where the knee is flat — use `double`. When the clusters are well
separated relative to `eps`, `float` is fine and halves the memory traffic.

## Non-finite input
Depth images, stereo disparity maps and some lidar drivers produce NaN at invalid pixels and infinite
coordinates at saturated ones. FFCL does **not** treat those as data: **filtering non-finite samples is
the caller's responsibility.** What the library does guarantee is that such input never crashes, never
hangs and never reaches undefined behaviour. Every entry point checks the samples and throws
`std::invalid_argument` with a message that names the contract.

The check reads the exponent bits rather than calling `std::isfinite`, so it keeps working under
`-ffast-math`. It costs one pass over the sample array per call, which is negligible next to a tree
build or an MST. The alternative — letting a NaN through — is worse than an exception: with a NaN
coordinate the Borůvka loop never merges a component and HDBSCAN walks off the end of the forest.

## Sanitizers
`-DFFCL_SANITIZE=address,undefined` adds `-fsanitize=address,undefined -fno-omit-frame-pointer
-fno-sanitize-recover=all -g` to the library, the tests and the benchmark. `-fno-sanitize-recover=all`
turns a UBSan report into an abort, so a finding fails a test instead of scrolling past in the log.

```sh
cmake -B test/build-asan -DMODE=gtest -DCMAKE_BUILD_TYPE=Release -DFFCL_SANITIZE=address,undefined .
cmake --build test/build-asan -j
ASAN_OPTIONS=detect_leaks=1 ctest --test-dir test/build-asan --output-on-failure
```

Run on 2026-12-07 with g++ 16.0.1 (ASan, UBSan and LeakSanitizer): all 54 test targets pass clean, and
so does a benchmark smoke path (every algorithm at n = 1 000, 2-D, one thread). The defects the run
covers, all fixed, none suppressed:

| finding | where | fix |
| --- | --- | --- |
| SEGV on empty input | `KMeans::fit` | k-means++ drew from `[0, n-1]` with `n = 0`. An empty input now returns an empty centroid vector. |
| heap-buffer-overflow in `select_n_elements` | `KMedoids` with `n_medoids > n_samples` | the release build has `NDEBUG`, so the assert in the random index draw was gone and the draw indexed past the end. It now throws `std::invalid_argument`. |
| heap-buffer-overflow in `ComponentShortestEdges::offer` | `HDBSCAN` on a NaN coordinate | a NaN edge weight never merged a component, the forest stayed inconsistent and the loop ran forever. Non-finite input is now rejected up front and the loop is bounded. |
| `std::length_error` from `vector::reserve` | `HDBSCAN` on empty input | an empty input now returns an empty label vector. |
| wrong result, no memory error | `translate_right_range_to_origin` | the feature count came from the right range, so with more than one sample only the first was translated and the rest stayed zero. The origin is now indexed modulo its own length. |

No false positives needed suppressing.

## Fuzzing
`fuzz/FuzzClustering.cpp` is a libFuzzer target over the clustering entry points. It is opt-in and
clang-only, so a normal build never pays for it:

```sh
cmake -B fuzz/build -DFFCL_FUZZ=ON -DCMAKE_CXX_COMPILER=clang++ .
cmake --build fuzz/build -j
./fuzz/build/ffcl_fuzz_clustering -max_total_time=300 fuzz/corpus fuzz/seeds
```

The input is a small structured record rather than raw bytes — sample count, feature count, coordinates
with reserved values for NaN and ±Inf, `eps`, `min_samples`, `k` — so the degenerate cases are reached on
purpose. It asserts only the invariants that must hold for any accepted input: a label per sample, every
label in range, at most `n` clusters, and the DBSCAN connectivity guarantee that two core points within
`eps` of each other carry the same label. `fuzz/seeds` holds ten hand-written seeds; `fuzz/corpus` is
where a run accumulates coverage and is gitignored.

A seven-minute run (996 454 executions, 1 291 corpus entries, `-timeout=15`) found no crash, no hang and
no invariant violation.

## Compiler flags and deployment
Release builds use `-O3`, not `-Ofast`, and do **not** pass `-march=native` unless you ask.

**`-Ofast` is wrong for this library.** It implies `-ffinite-math-only`, under which the compiler may
assume that no value is NaN or infinite. `std::isnan()` and `std::isfinite()` are then folded to a
constant and every NaN check in your code — and in the validation above — silently stops working. It also
folds the library's own comparisons against the infinity sentinel, which is why a clang build needs
`-fno-finite-math-only` alongside it. `-O3` keeps IEEE semantics and needs no such workaround. The regression test
is `DistancesTest.NaNPropagatesThroughTheSquaredEuclideanDistance`: it passes under `-O3` and fails under
`-Ofast`.

**`-march=native` is a deployment decision, not a default.** A binary built with it on a desktop does not
run on a different or older CPU — a Jetson, a Graviton, a field laptop — and the failure is `SIGILL` at
start-up, not a slow path. It is behind `-DFFCL_NATIVE_ARCH=ON` (default `OFF`). Turn it on when you build
on the target or for the target's exact `-march`.

### What the flags cost
Measured on the 2-D, n = 10 000 rows of [`benchmark/README.md`](benchmark/README.md), single-threaded,
median of three whole runs, geometric mean over the seven datasets, in ms. `-O3 + native` isolates the
`-Ofast` change; the last column is the new default against the old one.

| row | `-Ofast -march=native` | `-O3 -march=native` | `-O3` (default) | default / old |
| --- | --- | --- | --- | --- |
| build | 0.731 | 0.638 | 0.684 | **0.94** |
| knn | 0.339 | 0.335 | 0.364 | 1.08 |
| radius | 0.964 | 0.939 | 1.026 | 1.06 |
| dbscan | 1.629 | 1.636 | 1.893 | 1.16 |
| mst k=2 | 15.311 | 15.733 | 16.544 | 1.08 |
| mst k=5 | 16.268 | 16.618 | 17.215 | 1.06 |
| mst k=10 | 15.151 | 15.215 | 15.864 | 1.05 |
| mst_single k=2 (n = 5 000) | 17.605 | 18.465 | 21.373 | 1.20 |
| dendrogram k=2 | 15.973 | 16.478 | 17.340 | 1.09 |
| condensed k=2 | 15.772 | 16.338 | 17.148 | 1.09 |
| hdbscan k=2 | 15.909 | 16.447 | 17.263 | 1.09 |
| hdbscan k=10 | 16.090 | 16.066 | 16.757 | 1.04 |
| kmeans | 2.948 | 3.441 | 4.260 | **1.44** |
| kmedoids (n = 5 000) | 184.044 | 174.946 | 189.835 | 1.03 |

**The cost is material and it is not uniform.** The HDBSCAN family pays 4 to 9%, DBSCAN 16%, the
single-tree MST 21%, kNN 8% and radius search 6%. Tree construction is 6% *faster*. KMeans is the outlier
at **44% slower**: `-Ofast` lets the compiler reassociate and vectorise the distance and centroid
reductions, which `-O3` may not do because it has to preserve IEEE rounding. Most of the KMeans gap is the
`-Ofast` half; the rest is `-march=native`. If KMeans throughput matters more to you than NaN semantics,
`-DFFCL_OPTIMIZATION_FLAGS=-Ofast` still builds with it — but then filter non-finite samples
yourself, because the library's own validation is compiled away.

On a robot: build with the defaults, or cross-compile for the target's exact `-march`. Do not ship a
`-march=native` binary off the machine that built it.

## ROS 2 and deployment
`RelWithDebInfo` is the build type to ship, and the one a colcon workspace uses. It takes `-O2 -g` from
CMake's per-configuration flags and `-std=c++23`, the warning set and `-fopenmp` from this project's
`CMakeLists.txt`. The flags below are the deployment hardening on top of that; what the optimisation
level itself costs is in [What the flags cost](#what-the-flags-cost), and the NaN semantics behind the
choice of `-O3` in [Compiler flags and deployment](#compiler-flags-and-deployment).

The library needs C++23 and a standard library with `<mdspan>`, which means GCC 16. Humble (Ubuntu
22.04, GCC 11) and Jazzy (24.04, GCC 13) both ship a libstdc++ without it, so the package is built with
`g++-16`:

```sh
export CC=gcc-16 CXX=g++-16
```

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
| `-ffp-contract=off` | no FMA contraction, so a result does not change between x86-64 and aarch64 — a last-bit difference flips a sample in or out at the `eps` boundary |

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
and on `n_medoids > n_samples`, so a build with exceptions off does not compile — the `throw` in the
validation is rejected. `-fno-rtti` is fine: nothing in the headers uses `typeid` or `dynamic_cast`.

**OpenMP oversubscribes inside a `MultiThreadedExecutor`.** Each parallel region starts its own team of
`omp_get_max_threads()` threads, on top of the executor's. Leave `THREADS_ENABLED` at its default
`OFF` in a node that already runs several callbacks at once. If the loops are worth it, bound the team and pin it:

```sh
OMP_NUM_THREADS=2 OMP_PROC_BIND=true OMP_PLACES=cores
```

Without `OMP_PROC_BIND` and `OMP_PLACES` the threads migrate between cores and the spin barrier at the
end of each parallel region costs about 6 ms — the same order as the region's own work.

**`THREADS_ENABLED` does not propagate.** It is an `add_definitions`, which is directory-scoped: it
reaches this project's targets, not a consumer's. A package that links the library has to add

```cmake
target_compile_definitions(my_node PRIVATE THREADS_ENABLED=true)
```

itself. Without it the headers compile the sequential helpers and no OpenMP team is ever created,
whatever `-fopenmp` says.

**Sanitizers belong in CI, not in a deployment build.** `-DFFCL_SANITIZE=address,undefined` is a debugging
configuration (see [Sanitizers](#sanitizers)); it costs run time and memory and is not what a robot should
run.

**`_GLIBCXX_ASSERTIONS` is process-wide.** It changes inline code in the libstdc++ headers, so every
translation unit in the process has to agree. Do not enable it in your package while linking a prebuilt
dependency that was compiled without it — the two then see different definitions of the same inline
functions.

`./scripts/check-build-types.sh` configures and builds `Debug`, `Release`, `RelWithDebInfo` and
`MinSizeRel` and fails if one of them loses a flag.

## Limitations and TODO
The gaps below are known and deliberately left open rather than papered over.

- **The KD-tree build is entirely serial.** 1.0× on six threads at every dimension and sample count
  (1.1× in one 10-D cell): `KDTree::build` recurses on one thread and nothing in it is parallel. It is
  0.55 to 24.5 ms across the matrix, so not the bottleneck yet, but the one stage that never moves.
- **The single-tree Borůvka MST has no parallel path.** 1.0 to 1.2× at 10 000 and 50 000 samples; only
  the 200 000-sample cells reach 4.5×, and those are inflated. This is why 10-D / 200 000 exceeds an hour
  even on six threads — the k = 2 cell was killed by a 90-minute timeout and the rest were never reached.
- **No approximate mode.** There is no approximate k-NN and no neighbour-count cap, so there is no
  accuracy-for-speed trade to make: every query is exact. On a dense cloud that is the whole cost.
- **No outlier scores or soft membership.** There is no GLOSH and no HDBSCAN membership probability; a
  sample is either in a cluster or noise. Both would be useful for rejecting noise and weighting
  detections.
- **No tracking over time.** Nothing is incremental or streaming: no cluster-ID persistence, no
  frame-to-frame association, and the tree is not reused between frames. Every frame is clustered from
  scratch.
- **OpenMP only.** There is no way to plug in an existing executor or thread pool (a ROS 2 callback
  group, a TBB arena). Inside an already multi-threaded node the OpenMP team oversubscribes the cores.
- **No timing guarantees.** No worst-case runtime, no time budget, no early cancellation. Dense or
  degenerate clouds — a wall, a ground plane — blow up DBSCAN's neighbour counts and the run time with
  them. Approximate nearest-neighbour search would be the fix and is not implemented.
- **No memory reuse between frames.** The tree, the buffers and the label vectors are allocated per
  call, which hurts the worst-case latency more than the average.
- **Not benchmarked at robotics sizes.** The published matrix stops at 200 000 samples, but nothing in it
  is a lidar sweep or a downsampled stereo cloud with the parameter set a robot would use.
- **x86 only.** No aarch64 numbers (Jetson, Graviton) and no NEON tuning.

## Requirements and caveats
- **C++23 and g++ ≥ 16 or clang++ ≥ 21**, for `std::mdspan` (clang with libstdc++ 16 or libc++ 21);
  `common/Mdspan.hpp` has a local subset for a toolchain without it. GCC 16 is what this branch is tested
  and measured with; clang builds the library.
- **OpenMP** is linked by the CMake target; the headers only use it with `-DTHREADS_ENABLED=true`.
- Release builds use `-O3` and keep IEEE floating-point semantics. `-DFFCL_NATIVE_ARCH=ON` adds
  `-march=native`; see [Compiler flags and deployment](#compiler-flags-and-deployment).
- **Non-finite samples are rejected**, not clustered. See [Non-finite input](#non-finite-input).
- **`k` counts the sample itself.** `k_nearest_neighbors(2)` is the distance to the nearest *other*
  sample; `k = 1` gives all-zero core distances. DBSCAN's `min_samples` is the opposite convention.
- **The ranking metric follows the feature type**: squared Euclidean for floating point, squared
  Manhattan for integral.
- **Clustering is floating point only** — it takes averages and square roots. The tree alone accepts
  signed integral features, and `common::infinity<int>()` is `0`, so an integral-feature tree defaults to
  a single leaf.
- `predict` and `make_tree*` take the indexer by rvalue reference and consume it.
