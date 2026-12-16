// Degenerate-input regression tests.
//
// The contract these pin down (see the "Non-finite input" section of the README):
//
//   * empty input, one sample, two samples, all-identical samples and an all-noise cloud are valid
//     input: every entry point returns a result of the right size and never crashes, hangs or trips a
//     sanitizer;
//   * NaN and infinite coordinates are the caller's responsibility to filter. The library rejects them
//     with `std::invalid_argument` instead of walking them through the tree, the grid or the MST.

#include <gtest/gtest.h>

#include "ffcl/common/Views.hpp"
#include "ffcl/common/math/heuristics/SilhouetteMethod.hpp"
#include "ffcl/datastruct/UnionFind.hpp"
#include "ffcl/datastruct/bounds/Ball.hpp"
#include "ffcl/datastruct/grid/SparseGrid.hpp"
#include "ffcl/datastruct/matrix/PairwiseDistanceMatrix.hpp"
#include "ffcl/datastruct/matrix/PairwiseDistanceMatrixDynamic.hpp"
#include "ffcl/dbscan/DBSCAN.hpp"
#include "ffcl/hdbscan/HDBSCAN.hpp"
#include "ffcl/kmeans/KMeans.hpp"
#include "ffcl/kmedoids/KMedoids.hpp"
#include "ffcl/kmedoids/PAMBuild.hpp"
#include "ffcl/search/DualTreeTraverser.hpp"
#include "ffcl/search/SingleTreeTraverser.hpp"
#include "ffcl/search/buffer/Unsorted.hpp"

#include "base_fixtures/ClusteringFixtures.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <numeric>
#include <span>
#include <stdexcept>
#include <vector>

namespace {

using dType = float;

constexpr std::size_t kFeatures = 2;

using SamplesType = decltype(ffcl::make_samples_view(std::declval<std::vector<dType>&>(), kFeatures));
using IndexerType = ffcl::datastruct::KDTree<std::span<std::size_t>, SamplesType>;

auto make_indices(std::size_t n_samples) -> std::vector<std::size_t> {
    auto indices = std::vector<std::size_t>(n_samples);
    std::iota(indices.begin(), indices.end(), std::size_t{0});
    return indices;
}

// The fixture helper derives its leaf size from sqrt(n) and log2(n), which is not defined for an empty
// input, so the degenerate cases build the tree with fixed options instead.
auto build_tree(std::vector<dType>& data, std::vector<std::size_t>& indices) -> IndexerType {
    const auto samples = ffcl::make_samples_view(data, kFeatures);

    return IndexerType(std::span<std::size_t>(indices),
                       samples,
                       typename IndexerType::Options().bucket_size(8).max_depth(16));
}

auto run_dbscan(std::vector<dType>& data, dType radius, std::size_t min_samples) -> std::vector<std::size_t> {
    const auto samples = ffcl::make_samples_view(data, kFeatures);

    auto dbscan = ffcl::DBSCAN<IndexerType>();
    dbscan.set_options(typename ffcl::DBSCAN<IndexerType>::Options().radius(radius).min_samples(min_samples));
    return dbscan.predict(samples);
}

auto run_hdbscan(std::vector<dType>& data, std::size_t min_cluster_size) -> std::vector<std::size_t> {
    auto indices = make_indices(data.size() / kFeatures);
    auto tree    = build_tree(data, indices);

    auto hdbscan = ffcl::HDBSCAN<IndexerType>();
    hdbscan.set_options(typename ffcl::HDBSCAN<IndexerType>::Options()
                            .k_nearest_neighbors(2)
                            .min_cluster_size(min_cluster_size)
                            .allow_single_cluster(true));
    return hdbscan.predict(std::move(tree));
}

auto run_knn(std::vector<dType>& data, std::size_t query_index, std::size_t k) -> std::size_t {
    auto indices  = make_indices(data.size() / kFeatures);
    auto tree     = build_tree(data, indices);
    auto searcher = ffcl::search::SingleTreeTraverser<IndexerType>(std::move(tree));

    auto buffer = searcher(ffcl::search::buffer::Unsorted(searcher.features(query_index), k));
    return buffer.size();
}

auto run_radius(std::vector<dType>& data, std::size_t query_index, dType radius) -> std::size_t {
    auto indices  = make_indices(data.size() / kFeatures);
    auto tree     = build_tree(data, indices);
    auto searcher = ffcl::search::SingleTreeTraverser<IndexerType>(std::move(tree));

    auto buffer = searcher(
        ffcl::search::buffer::Unsorted(ffcl::datastruct::bounds::Ball(searcher.features(query_index), radius)));
    return buffer.size();
}

// Every label is either noise (0) or one of at most `n_samples` clusters.
template <typename Labels>
void expect_labels_in_range(const Labels& labels, std::size_t n_samples) {
    ASSERT_EQ(labels.size(), n_samples);
    for (const auto& label : labels) {
        EXPECT_LE(static_cast<std::size_t>(label), n_samples);
    }
}

// ------------------------------------------------------------------------------------------------
//  empty input
// ------------------------------------------------------------------------------------------------

TEST(DegenerateInputTest, EmptyInputBuildsAnEmptyTree) {
    auto data    = std::vector<dType>{};
    auto indices = std::vector<std::size_t>{};

    const auto tree = build_tree(data, indices);

    EXPECT_EQ(tree.n_samples(), 0u);
}

TEST(DegenerateInputTest, EmptyInputReturnsEmptyResults) {
    auto data    = std::vector<dType>{};
    auto indices = std::vector<std::size_t>{};
    auto samples = ffcl::make_samples_view(data, kFeatures);

    EXPECT_TRUE(run_dbscan(data, 0.5f, 2).empty());

    {
        auto tree    = build_tree(data, indices);
        auto hdbscan = ffcl::HDBSCAN<IndexerType>();
        hdbscan.set_options(typename ffcl::HDBSCAN<IndexerType>::Options().k_nearest_neighbors(2).min_cluster_size(2));
        EXPECT_TRUE(hdbscan.predict(std::move(tree)).empty());
    }
    {
        auto kmeans = ffcl::KMeans<dType>(2);
        EXPECT_TRUE(kmeans.fit(samples).empty());
        EXPECT_TRUE(kmeans.predict(samples).empty());
    }
    {
        auto kmedoids = ffcl::KMedoids<dType>(2);
        EXPECT_TRUE(kmedoids.fit(samples).empty());
        EXPECT_TRUE(kmedoids.predict(samples).empty());
    }
}

// ------------------------------------------------------------------------------------------------
//  one sample
// ------------------------------------------------------------------------------------------------

TEST(DegenerateInputTest, OneSampleIsItsOwnNeighbourAndItsOwnCluster) {
    auto data = std::vector<dType>{0.0f, 0.0f};

    EXPECT_EQ(run_knn(data, 0, 1), 1u);
    EXPECT_EQ(run_radius(data, 0, 0.5f), 1u);

    // a single sample cannot reach the core threshold of two other samples, so it is noise
    const auto dbscan_labels = run_dbscan(data, 0.5f, 1);
    ASSERT_EQ(dbscan_labels.size(), 1u);
    EXPECT_EQ(dbscan_labels[0], 0u);

    const auto hdbscan_labels = run_hdbscan(data, 1);
    ASSERT_EQ(hdbscan_labels.size(), 1u);
    expect_labels_in_range(hdbscan_labels, 1);

    const auto samples = ffcl::make_samples_view(data, kFeatures);

    auto kmeans  = ffcl::KMeans<dType>(1);
    auto centres = kmeans.fit(samples);
    ASSERT_EQ(centres.size(), kFeatures);
    EXPECT_FLOAT_EQ(centres[0], 0.0f);
    EXPECT_FLOAT_EQ(centres[1], 0.0f);
    EXPECT_EQ(kmeans.predict(samples).size(), 1u);

    auto kmedoids = ffcl::KMedoids<dType>(1);
    EXPECT_EQ(kmedoids.fit(samples).size(), 1u);
    EXPECT_EQ(kmedoids.predict(samples).size(), 1u);
}

// ------------------------------------------------------------------------------------------------
//  two samples
// ------------------------------------------------------------------------------------------------

TEST(DegenerateInputTest, TwoSamplesAreFoundAndClustered) {
    auto data = std::vector<dType>{0.0f, 0.0f, 1.0f, 0.0f};

    EXPECT_EQ(run_knn(data, 0, 2), 2u);
    EXPECT_EQ(run_radius(data, 0, 0.5f), 1u);
    EXPECT_EQ(run_radius(data, 0, 2.0f), 2u);

    const auto dbscan_labels = run_dbscan(data, 2.0f, 1);
    ASSERT_EQ(dbscan_labels.size(), 2u);
    EXPECT_EQ(dbscan_labels[0], dbscan_labels[1]);
    EXPECT_NE(dbscan_labels[0], 0u);

    const auto hdbscan_labels = run_hdbscan(data, 2);
    expect_labels_in_range(hdbscan_labels, 2);

    const auto samples = ffcl::make_samples_view(data, kFeatures);

    auto kmeans  = ffcl::KMeans<dType>(2);
    auto centres = kmeans.fit(samples);
    ASSERT_EQ(centres.size(), 2 * kFeatures);
    expect_labels_in_range(kmeans.predict(samples), 2);

    auto kmedoids = ffcl::KMedoids<dType>(2);
    EXPECT_EQ(kmedoids.fit(samples).size(), 2u);
    expect_labels_in_range(kmedoids.predict(samples), 2);
}

// ------------------------------------------------------------------------------------------------
//  all-identical samples
// ------------------------------------------------------------------------------------------------

TEST(DegenerateInputTest, AllIdenticalSamplesStayInOneCluster) {
    auto data = std::vector<dType>{};
    for (std::size_t sample_index = 0; sample_index < 8; ++sample_index) {
        data.insert(data.end(), {1.0f, 1.0f});
    }

    // every neighbour is at distance zero
    EXPECT_EQ(run_knn(data, 0, 3), 3u);
    EXPECT_EQ(run_radius(data, 0, 0.5f), 8u);

    const auto dbscan_labels = run_dbscan(data, 0.5f, 2);
    ASSERT_EQ(dbscan_labels.size(), 8u);
    EXPECT_EQ(ffcl::fixtures::count_clusters(dbscan_labels, std::size_t{0}), 1u);
    EXPECT_EQ(std::count(dbscan_labels.begin(), dbscan_labels.end(), std::size_t{0}), 0);

    const auto hdbscan_labels = run_hdbscan(data, 2);
    ASSERT_EQ(hdbscan_labels.size(), 8u);
    EXPECT_EQ(ffcl::fixtures::count_clusters(hdbscan_labels, std::size_t{0}), 1u);

    const auto samples = ffcl::make_samples_view(data, kFeatures);

    // both centroid-based algorithms collapse to a single distinct position
    auto       kmeans  = ffcl::KMeans<dType>(2);
    const auto centres = kmeans.fit(samples);
    ASSERT_EQ(centres.size(), 2 * kFeatures);
    for (std::size_t feature_index = 0; feature_index < kFeatures; ++feature_index) {
        EXPECT_FLOAT_EQ(centres[feature_index], 1.0f);
        EXPECT_FLOAT_EQ(centres[kFeatures + feature_index], 1.0f);
    }
    const auto kmeans_labels = kmeans.predict(samples);
    EXPECT_EQ(ffcl::fixtures::count_distinct_labels(kmeans_labels), 1u);

    auto kmedoids = ffcl::KMedoids<dType>(2);
    kmedoids.fit(samples);
    const auto kmedoids_labels = kmedoids.predict(samples);
    ASSERT_EQ(kmedoids_labels.size(), 8u);
    EXPECT_EQ(ffcl::fixtures::count_distinct_labels(kmedoids_labels), 1u);
}

// ------------------------------------------------------------------------------------------------
//  non-finite coordinates
// ------------------------------------------------------------------------------------------------

[[maybe_unused]] auto samples_with_nan() -> std::vector<dType> {
    const auto nan = std::numeric_limits<dType>::quiet_NaN();
    return {0.0f, 0.0f, 1.0f, 0.0f, nan, 0.0f, 0.0f, nan};
}

[[maybe_unused]] auto samples_with_infinity() -> std::vector<dType> {
    const auto inf = std::numeric_limits<dType>::infinity();
    return {0.0f, 0.0f, 1.0f, 0.0f, inf, 0.0f, 0.0f, -inf};
}

TEST(DegenerateInputTest, NaNCoordinatesAreRejectedByEveryEntryPoint) {
#if FFCL_VALIDATE_INPUT == 1
    auto data    = samples_with_nan();
    auto indices = make_indices(data.size() / kFeatures);
    auto samples = ffcl::make_samples_view(data, kFeatures);

    EXPECT_THROW(build_tree(data, indices), std::invalid_argument);
    EXPECT_THROW(run_dbscan(data, 0.5f, 2), std::invalid_argument);

    auto kmeans = ffcl::KMeans<dType>(2);
    EXPECT_THROW(kmeans.fit(samples), std::invalid_argument);

    auto kmedoids = ffcl::KMedoids<dType>(2);
    EXPECT_THROW(kmedoids.fit(samples), std::invalid_argument);
#else
    // With FFCL_VALIDATE_INPUT=0 non-finite samples are the caller's precondition, not an exception.
    GTEST_SKIP() << "FFCL_VALIDATE_INPUT is off";
#endif
}

TEST(DegenerateInputTest, InfiniteCoordinatesAreRejectedByEveryEntryPoint) {
#if FFCL_VALIDATE_INPUT == 1
    auto data    = samples_with_infinity();
    auto indices = make_indices(data.size() / kFeatures);
    auto samples = ffcl::make_samples_view(data, kFeatures);

    EXPECT_THROW(build_tree(data, indices), std::invalid_argument);
    EXPECT_THROW(run_dbscan(data, 0.5f, 2), std::invalid_argument);

    auto kmeans = ffcl::KMeans<dType>(2);
    EXPECT_THROW(kmeans.fit(samples), std::invalid_argument);

    auto kmedoids = ffcl::KMedoids<dType>(2);
    EXPECT_THROW(kmedoids.fit(samples), std::invalid_argument);
#else
    GTEST_SKIP() << "FFCL_VALIDATE_INPUT is off";
#endif
}

// The grid path of DBSCAN (up to three features) never builds a tree, so it validates on its own.
TEST(DegenerateInputTest, NaNCoordinatesAreRejectedByTheGridPath) {
#if FFCL_VALIDATE_INPUT == 1
    auto data = samples_with_nan();

    auto dbscan = ffcl::DBSCAN<IndexerType>();
    dbscan.set_options(typename ffcl::DBSCAN<IndexerType>::Options().radius(0.5f).min_samples(2));

    EXPECT_THROW(dbscan.predict(ffcl::make_samples_view(data, kFeatures)), std::invalid_argument);
#else
    GTEST_SKIP() << "FFCL_VALIDATE_INPUT is off";
#endif
}

// A non-finite coordinate would poison a whole row and column of a precomputed distance matrix, and a
// query point with one has no nearest neighbour: both are refused rather than answered arbitrarily.
TEST(DegenerateInputTest, NonFiniteMatricesAndQueriesAreRejected) {
#if FFCL_VALIDATE_INPUT == 1
    for (auto data : {samples_with_nan(), samples_with_infinity()}) {
        const auto samples = ffcl::make_samples_view(data, kFeatures);
        EXPECT_THROW(ffcl::datastruct::PairwiseDistanceMatrix<SamplesType>{samples}, std::invalid_argument);
    }
    auto data     = std::vector<dType>{0.0f, 0.0f, 1.0f, 0.0f, 5.0f, 5.0f};
    auto indices  = make_indices(data.size() / kFeatures);
    auto searcher = ffcl::search::SingleTreeTraverser(build_tree(data, indices));

    for (const auto bad : {std::numeric_limits<dType>::quiet_NaN(), std::numeric_limits<dType>::infinity()}) {
        const auto query = std::vector<dType>{0.0f, bad};
        const auto point = std::span<const dType, std::dynamic_extent>(query);
        EXPECT_THROW(searcher(ffcl::search::buffer::Unsorted(point, std::size_t{1})), std::invalid_argument);
        EXPECT_THROW(searcher(ffcl::search::buffer::Unsorted(ffcl::datastruct::bounds::Ball(point, dType{1}))),
                     std::invalid_argument);
    }
#else
    GTEST_SKIP() << "FFCL_VALIDATE_INPUT is off";
#endif
}

// A query is a span of coordinates. One with another feature count than the tree's was read past its end
// (a shorter one) or truncated (a longer one); it is a shape error, refused whatever FFCL_VALIDATE_INPUT says.
TEST(DegenerateInputTest, AQueryOfAnotherFeatureCountIsRejected) {
    auto data     = std::vector<dType>{0.0f, 0.0f, 1.0f, 0.0f, 5.0f, 5.0f};
    auto indices  = make_indices(data.size() / kFeatures);
    auto searcher = ffcl::search::SingleTreeTraverser(build_tree(data, indices));

    for (const auto& query : {std::vector<dType>{0.0f}, std::vector<dType>{0.0f, 0.0f, 0.0f}}) {
        const auto point = std::span<const dType>(query);
        EXPECT_THROW(searcher(ffcl::search::buffer::Unsorted(point, std::size_t{1})), std::invalid_argument)
            << query.size() << " coordinates";
        EXPECT_THROW(searcher(ffcl::search::buffer::Unsorted(ffcl::datastruct::bounds::Ball(point, dType{1}))),
                     std::invalid_argument)
            << query.size() << " coordinates";

        auto batch = std::vector<decltype(ffcl::search::buffer::Unsorted(point, std::size_t{1}))>{};
        batch.push_back(ffcl::search::buffer::Unsorted(point, std::size_t{1}));
        EXPECT_THROW(searcher(std::move(batch)), std::invalid_argument) << query.size() << " coordinates";
    }
    // a dual-tree step between a query tree and a reference tree of other feature counts
    auto       wide_data    = std::vector<dType>{0.0f, 0.0f, 0.0f, 1.0f, 1.0f, 1.0f};
    auto       wide_indices = make_indices(2);
    const auto wide_samples = ffcl::make_samples_view(wide_data, 3);
    using WideIndexerType   = ffcl::datastruct::KDTree<std::span<std::size_t>, decltype(wide_samples)>;
    const auto wide_tree    = WideIndexerType(std::span<std::size_t>(wide_indices),
                                              wide_samples,
                                              typename WideIndexerType::Options().bucket_size(8));

    const auto traverser   = ffcl::search::DualTreeTraverser(build_tree(data, indices));
    const auto union_find  = ffcl::datastruct::UnionFind<std::size_t>(data.size() / kFeatures);
    const auto core_values = std::vector<dType>(data.size() / kFeatures, dType{0});
    EXPECT_THROW(traverser.dtt_shortest_edge(wide_tree, union_find, core_values.data()), std::invalid_argument);
}

// An integer tree refuses samples whose squared Manhattan diameter does not fit its type, which bounds every
// distance between two samples. A query can lie anywhere, so one far enough from the samples overflowed the
// squared distance (signed overflow, undefined behaviour) and the samples were ranked by the wrapped values.
TEST(DegenerateInputTest, AnIntegralQueryWhoseSquaredDistanceOverflowsIsRejected) {
#if FFCL_VALIDATE_INPUT == 1
    using IntegerType = int;
    // a Manhattan diameter of 46340, the largest whose square fits an int
    auto data    = std::vector<IntegerType>{0, 0, 20000, 26340, 1, 1, 10000, 10000};
    auto indices = make_indices(4);
    auto samples = ffcl::make_samples_view(data, kFeatures);

    using IntegerIndexerType = ffcl::datastruct::KDTree<std::span<std::size_t>, decltype(samples)>;
    const auto searcher =
        ffcl::search::SingleTreeTraverser(IntegerIndexerType(std::span<std::size_t>(indices),
                                                             samples,
                                                             typename IntegerIndexerType::Options().bucket_size(1)));

    // 46341 from (20000, 26340)
    const auto far_query = std::vector<IntegerType>{-1, 0};
    const auto far_point = std::span<const IntegerType>(far_query);
    EXPECT_THROW(searcher(ffcl::search::buffer::Unsorted(far_point, std::size_t{4})), std::invalid_argument);
    EXPECT_THROW(searcher(ffcl::search::buffer::Unsorted(ffcl::datastruct::bounds::Ball(far_point, IntegerType{1}))),
                 std::invalid_argument);

    // a query inside the samples' box is answered
    const auto near_query = std::vector<IntegerType>{1, 0};
    const auto nearest    = searcher(ffcl::search::buffer::Unsorted(std::span<const IntegerType>(near_query), 1));
    ASSERT_EQ(nearest.size(), 1u);
    EXPECT_TRUE(nearest.closest_index() == 0u || nearest.closest_index() == 2u);
#else
    GTEST_SKIP() << "FFCL_VALIDATE_INPUT is off: a query's distances are the caller's precondition";
#endif
}

// With FFCL_VALIDATE_INPUT off a non-finite sample is a caller precondition and the result is unspecified, but
// the MST must still not read or write out of bounds: a NaN or infinite weight never becomes a component's
// shortest edge, so Boruvka stops and reports the input with std::runtime_error.
TEST(DegenerateInputTest, HDBSCANReportsNonFiniteSamplesWhenValidationIsOff) {
#if FFCL_VALIDATE_INPUT == 1
    GTEST_SKIP() << "FFCL_VALIDATE_INPUT is on: the tree rejects non-finite samples first";
#else
    using SingleTraverser = ffcl::search::SingleTreeTraverser<IndexerType>;

    for (const auto bad : {std::numeric_limits<dType>::quiet_NaN(), std::numeric_limits<dType>::infinity()}) {
        // a 6 x 6 lattice with two bad coordinates, enough samples for several leaves
        auto data = std::vector<dType>{};
        for (std::size_t sample_index = 0; sample_index < 36; ++sample_index) {
            data.push_back(static_cast<dType>(sample_index % 6));
            data.push_back(static_cast<dType>(sample_index / 6));
        }
        data[2 * 7 + 1] = bad;
        data[2 * 30]    = bad;

        for (const auto k : {std::size_t{1}, std::size_t{3}}) {
            auto       indices = make_indices(data.size() / kFeatures);
            const auto samples = ffcl::make_samples_view(data, kFeatures);
            const auto tree =
                IndexerType(std::span<std::size_t>(indices), samples, typename IndexerType::Options().bucket_size(4));

            const auto dual = ffcl::HDBSCAN<IndexerType>(
                typename ffcl::HDBSCAN<IndexerType>::Options().k_nearest_neighbors(k).min_cluster_size(2));
            EXPECT_THROW(dual.predict(tree), std::runtime_error) << "bad " << bad << " k " << k;

            const auto single = ffcl::HDBSCAN<IndexerType, SingleTraverser>(
                typename ffcl::HDBSCAN<IndexerType, SingleTraverser>::Options().k_nearest_neighbors(k).min_cluster_size(
                    2));
            EXPECT_THROW(single.predict(tree), std::runtime_error) << "bad " << bad << " k " << k;
        }
    }
#endif
}

// An integer tree squares the Manhattan distance in the feature type. The constructor bounds the squared
// Manhattan diameter of the box once, in unsigned arithmetic, and refuses a tree whose distances could
// overflow. With the switch off this is the caller's precondition.
TEST(DegenerateInputTest, IntegerTreeRejectsASquaredDistanceThatWouldOverflow) {
#if FFCL_VALIDATE_INPUT == 1
    using IntegerType = int;
    auto data         = std::vector<IntegerType>{0, 0, 60000, 0};
    auto indices      = make_indices(2);
    auto samples      = ffcl::make_samples_view(data, kFeatures);

    using IntegerIndexerType = ffcl::datastruct::KDTree<std::span<std::size_t>, decltype(samples)>;

    EXPECT_THROW(IntegerIndexerType(std::span<std::size_t>(indices),
                                    samples,
                                    typename IntegerIndexerType::Options().bucket_size(8).max_depth(16)),
                 std::invalid_argument);
#else
    GTEST_SKIP() << "FFCL_VALIDATE_INPUT is off: large integer coordinates need int64_t or floating point";
#endif
}

// ------------------------------------------------------------------------------------------------
//  an all-noise cloud
// ------------------------------------------------------------------------------------------------

TEST(DegenerateInputTest, AllNoiseCloudProducesNoDBSCANCluster) {
    // 16 samples spread over a wide range, radius 0.5: nothing is within reach of anything
    auto data = std::vector<dType>{};
    for (std::size_t sample_index = 0; sample_index < 16; ++sample_index) {
        data.insert(data.end(), {static_cast<dType>(sample_index) * 6.0f, static_cast<dType>(sample_index) * 3.0f});
    }

    const auto labels = run_dbscan(data, 0.5f, 2);
    ASSERT_EQ(labels.size(), 16u);
    EXPECT_EQ(std::count(labels.begin(), labels.end(), std::size_t{0}), 16);
}

TEST(DegenerateInputTest, AllNoiseCloudStillYieldsAFullPartitionFromTheOthers) {
    auto data = std::vector<dType>{};
    for (std::size_t sample_index = 0; sample_index < 16; ++sample_index) {
        data.insert(data.end(), {static_cast<dType>(sample_index) * 6.0f, static_cast<dType>(sample_index) * 3.0f});
    }
    const auto samples = ffcl::make_samples_view(data, kFeatures);

    // HDBSCAN always partitions: it returns a label per sample, in range.
    expect_labels_in_range(run_hdbscan(data, 2), 16);

    auto kmeans = ffcl::KMeans<dType>(2);
    kmeans.fit(samples);
    expect_labels_in_range(kmeans.predict(samples), 16);

    auto kmedoids = ffcl::KMedoids<dType>(2);
    kmedoids.fit(samples);
    expect_labels_in_range(kmedoids.predict(samples), 16);
}

// ------------------------------------------------------------------------------------------------
//  policy: k larger than the sample count
// ------------------------------------------------------------------------------------------------

// KMedoids needs `k` distinct sample indices. Requesting more used to abort inside the random draw;
// it now throws before anything is allocated.
TEST(DegenerateInputTest, KMedoidsRejectsMoreMedoidsThanSamples) {
    auto data    = std::vector<dType>{0.0f, 0.0f, 1.0f, 0.0f};
    auto samples = ffcl::make_samples_view(data, kFeatures);

    auto kmedoids = ffcl::KMedoids<dType>(3);
    EXPECT_THROW(kmedoids.fit(samples), std::invalid_argument);
}

// A samples view of zero features cannot come from `make_samples_view`, but an mdspan built by hand can hold
// one. Every entry point must handle it without a division by zero or a read out of bounds: KMeans and
// KMedoids have no space for a centroid and refuse it, the grid cannot be built over it, and everything else
// sees samples that all coincide.
TEST(DegenerateInputTest, ASamplesViewOfZeroFeaturesNeverCrashesAnEntryPoint) {
    using ZeroSamples = ffcl::SamplesView<const dType>;
    using ZeroTree    = ffcl::datastruct::KDTree<std::span<std::size_t>, ZeroSamples>;
    using ZeroGrid    = ffcl::datastruct::grid::SparseGrid<ZeroSamples>;

    const auto data    = std::vector<dType>(6, 0.5f);
    const auto samples = ZeroSamples(data.data(), 3, 0);
    const auto labels  = std::vector<std::size_t>{0, 1, 1};
    auto       indices = make_indices(3);

    const auto all_equal = [](const auto& values) {
        return values.size() == 3 && std::ranges::all_of(values, [&](const auto& value) { return value == values[0]; });
    };

    EXPECT_THROW(ffcl::KMeans<dType>(1).fit(samples), std::invalid_argument);
    EXPECT_THROW(ffcl::KMedoids<dType>(1).fit(samples), std::invalid_argument);

    auto grid = ZeroGrid();
    EXPECT_FALSE(grid.build(samples, ZeroGrid::Options().radius(1.0f)));
    EXPECT_THROW(ffcl::DBSCAN<ZeroGrid>().predict(samples, ZeroGrid::Options().radius(1.0f)), std::invalid_argument);

    EXPECT_TRUE(all_equal(ffcl::DBSCAN<ZeroTree>(ffcl::DBSCAN<ZeroTree>::Options().radius(1.0f)).predict(samples)));
    EXPECT_TRUE(all_equal(ffcl::DBSCAN<>(ffcl::DBSCAN<>::Options().radius(1.0)).predict(samples)));

    const auto tree = ZeroTree(std::span(indices), samples);
    EXPECT_EQ(tree.n_features(), 0u);
    EXPECT_TRUE(all_equal(
        ffcl::dbscan::TreeDBSCAN<ZeroTree>(ffcl::dbscan::TreeDBSCAN<ZeroTree>::Options().radius(1.0f)).predict(tree)));
    EXPECT_EQ(ffcl::HDBSCAN<ZeroTree>(ffcl::HDBSCAN<ZeroTree>::Options().k_nearest_neighbors(1).min_cluster_size(2))
                  .predict(tree)
                  .size(),
              3u);

    const auto matrix = ffcl::datastruct::PairwiseDistanceMatrix(samples);
    EXPECT_EQ(matrix(0, 2), 0.0f);
    EXPECT_EQ(ffcl::datastruct::PairwiseDistanceMatrixDynamic(samples)(1, 2), 0.0f);
    EXPECT_NO_THROW(ffcl::pam::build(samples, 1));

    EXPECT_EQ(ffcl::common::math::heuristics::cohesion(samples, labels).size(), 3u);
    EXPECT_EQ(ffcl::common::math::heuristics::separation(samples, labels).size(), 3u);
    EXPECT_EQ(ffcl::common::math::heuristics::silhouette(samples, labels).size(), 3u);
}

}  // namespace
