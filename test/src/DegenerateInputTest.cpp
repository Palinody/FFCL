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

#include "ffcl/datastruct/matrix/PairwiseDistanceMatrix.hpp"
#include "ffcl/dbscan/DBSCAN.hpp"
#include "ffcl/hdbscan/HDBSCAN.hpp"
#include "ffcl/kmeans/KMeans.hpp"
#include "ffcl/kmedoids/KMedoids.hpp"
#include "ffcl/search/SingleTreeTraverser.hpp"
#include "ffcl/search/buffer/Unsorted.hpp"

#include "base_fixtures/ClusteringFixtures.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <tuple>
#include <utility>
#include <vector>

namespace {

using dType = float;

using IndicesIterator = std::vector<std::size_t>::iterator;
using SamplesIterator = std::vector<dType>::iterator;
using IndexerType     = ffcl::datastruct::KDTree<IndicesIterator, SamplesIterator>;

constexpr std::size_t kFeatures = 2;

// The fixture helper derives its leaf size and depth from the sample count, so the degenerate cases build
// the tree with fixed options instead.
auto build_tree(std::vector<dType>& data, std::vector<std::size_t>& indices) -> IndexerType {
    return IndexerType(indices.begin(),
                       indices.end(),
                       data.begin(),
                       data.end(),
                       kFeatures,
                       typename IndexerType::Options().bucket_size(8).max_depth(16));
}

auto make_indices(std::size_t n_samples) -> std::vector<std::size_t> {
    auto indices = std::vector<std::size_t>(n_samples);
    std::iota(indices.begin(), indices.end(), std::size_t{0});
    return indices;
}

auto run_dbscan(std::vector<dType>& data, dType radius, std::size_t min_samples) -> std::vector<std::size_t> {
    auto dbscan = ffcl::DBSCAN<IndexerType>();
    dbscan.set_options(typename ffcl::DBSCAN<IndexerType>::Options().radius(radius).min_samples(min_samples));
    return dbscan.predict(data.begin(), data.end(), kFeatures);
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

    auto buffer = searcher(ffcl::search::buffer::Unsorted<SamplesIterator>(searcher.features_range_first(query_index),
                                                                           searcher.features_range_last(query_index),
                                                                           k));
    return buffer.size();
}

auto run_radius(std::vector<dType>& data, std::size_t query_index, dType radius) -> std::size_t {
    auto indices  = make_indices(data.size() / kFeatures);
    auto tree     = build_tree(data, indices);
    auto searcher = ffcl::search::SingleTreeTraverser<IndexerType>(std::move(tree));

    auto ball_view = ffcl::datastruct::bounds::BallView(searcher.features_range_first(query_index),
                                                        searcher.features_range_last(query_index),
                                                        radius);
    using BallType = decltype(ball_view);

    auto buffer = searcher(ffcl::search::buffer::Unsorted<SamplesIterator, BallType>(std::move(ball_view)));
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

    EXPECT_TRUE(run_dbscan(data, 0.5f, 2).empty());

    {
        auto tree    = build_tree(data, indices);
        auto hdbscan = ffcl::HDBSCAN<IndexerType>();
        hdbscan.set_options(typename ffcl::HDBSCAN<IndexerType>::Options().k_nearest_neighbors(2).min_cluster_size(2));
        EXPECT_TRUE(hdbscan.predict(std::move(tree)).empty());
    }
    {
        auto kmeans = ffcl::KMeans<dType>(2);
        EXPECT_TRUE(kmeans.fit(data.begin(), data.end(), kFeatures).empty());
        EXPECT_TRUE(kmeans.predict(data.begin(), data.end(), kFeatures).empty());
    }
    {
        auto kmedoids = ffcl::KMedoids<dType>(2);
        EXPECT_TRUE(kmedoids.fit(data.begin(), data.end(), kFeatures).empty());
        EXPECT_TRUE(kmedoids.predict(data.begin(), data.end(), kFeatures).empty());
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

    auto kmeans  = ffcl::KMeans<dType>(1);
    auto centres = kmeans.fit(data.begin(), data.end(), kFeatures);
    ASSERT_EQ(centres.size(), kFeatures);
    EXPECT_FLOAT_EQ(centres[0], 0.0f);
    EXPECT_FLOAT_EQ(centres[1], 0.0f);
    EXPECT_EQ(kmeans.predict(data.begin(), data.end(), kFeatures).size(), 1u);

    auto kmedoids = ffcl::KMedoids<dType>(1);
    EXPECT_EQ(kmedoids.fit(data.begin(), data.end(), kFeatures).size(), 1u);
    EXPECT_EQ(kmedoids.predict(data.begin(), data.end(), kFeatures).size(), 1u);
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

    auto kmeans  = ffcl::KMeans<dType>(2);
    auto centres = kmeans.fit(data.begin(), data.end(), kFeatures);
    ASSERT_EQ(centres.size(), 2 * kFeatures);
    expect_labels_in_range(kmeans.predict(data.begin(), data.end(), kFeatures), 2);

    auto kmedoids = ffcl::KMedoids<dType>(2);
    EXPECT_EQ(kmedoids.fit(data.begin(), data.end(), kFeatures).size(), 2u);
    expect_labels_in_range(kmedoids.predict(data.begin(), data.end(), kFeatures), 2);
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

    // both centroid-based algorithms collapse to a single distinct position
    auto       kmeans  = ffcl::KMeans<dType>(2);
    const auto centres = kmeans.fit(data.begin(), data.end(), kFeatures);
    ASSERT_EQ(centres.size(), 2 * kFeatures);
    for (std::size_t feature_index = 0; feature_index < kFeatures; ++feature_index) {
        EXPECT_FLOAT_EQ(centres[feature_index], 1.0f);
        EXPECT_FLOAT_EQ(centres[kFeatures + feature_index], 1.0f);
    }
    const auto kmeans_labels = kmeans.predict(data.begin(), data.end(), kFeatures);
    EXPECT_EQ(ffcl::fixtures::count_distinct_labels(kmeans_labels), 1u);

    auto kmedoids = ffcl::KMedoids<dType>(2);
    kmedoids.fit(data.begin(), data.end(), kFeatures);
    const auto kmedoids_labels = kmedoids.predict(data.begin(), data.end(), kFeatures);
    ASSERT_EQ(kmedoids_labels.size(), 8u);
    EXPECT_EQ(ffcl::fixtures::count_distinct_labels(kmedoids_labels), 1u);
}

// ------------------------------------------------------------------------------------------------
//  non-finite coordinates
// ------------------------------------------------------------------------------------------------

auto samples_with_nan() -> std::vector<dType> {
    const auto nan = std::numeric_limits<dType>::quiet_NaN();
    return {0.0f, 0.0f, 1.0f, 0.0f, nan, 0.0f, 0.0f, nan};
}

auto samples_with_infinity() -> std::vector<dType> {
    const auto inf = std::numeric_limits<dType>::infinity();
    return {0.0f, 0.0f, 1.0f, 0.0f, inf, 0.0f, 0.0f, -inf};
}

TEST(DegenerateInputTest, NaNCoordinatesAreRejectedByEveryEntryPoint) {
#if FFCL_VALIDATE_INPUT != 1
    GTEST_SKIP() << "FFCL_VALIDATE_INPUT is off: non-finite input is a caller precondition";
#endif
    auto data    = samples_with_nan();
    auto indices = make_indices(data.size() / kFeatures);

    EXPECT_THROW(build_tree(data, indices), std::invalid_argument);
    EXPECT_THROW(run_dbscan(data, 0.5f, 2), std::invalid_argument);

    auto kmeans = ffcl::KMeans<dType>(2);
    EXPECT_THROW(kmeans.fit(data.begin(), data.end(), kFeatures), std::invalid_argument);

    auto kmedoids = ffcl::KMedoids<dType>(2);
    EXPECT_THROW(kmedoids.fit(data.begin(), data.end(), kFeatures), std::invalid_argument);
}

TEST(DegenerateInputTest, InfiniteCoordinatesAreRejectedByEveryEntryPoint) {
#if FFCL_VALIDATE_INPUT != 1
    GTEST_SKIP() << "FFCL_VALIDATE_INPUT is off: non-finite input is a caller precondition";
#endif
    auto data    = samples_with_infinity();
    auto indices = make_indices(data.size() / kFeatures);

    EXPECT_THROW(build_tree(data, indices), std::invalid_argument);
    EXPECT_THROW(run_dbscan(data, 0.5f, 2), std::invalid_argument);

    auto kmeans = ffcl::KMeans<dType>(2);
    EXPECT_THROW(kmeans.fit(data.begin(), data.end(), kFeatures), std::invalid_argument);

    auto kmedoids = ffcl::KMedoids<dType>(2);
    EXPECT_THROW(kmedoids.fit(data.begin(), data.end(), kFeatures), std::invalid_argument);
}

// The grid path of DBSCAN (up to three features) never builds a tree, so it validates on its own.
TEST(DegenerateInputTest, NaNCoordinatesAreRejectedByTheGridPath) {
#if FFCL_VALIDATE_INPUT != 1
    GTEST_SKIP() << "FFCL_VALIDATE_INPUT is off: non-finite input is a caller precondition";
#endif
    auto data = samples_with_nan();

    auto dbscan = ffcl::DBSCAN<IndexerType>();
    dbscan.set_options(typename ffcl::DBSCAN<IndexerType>::Options().radius(0.5f).min_samples(2));

    EXPECT_THROW(dbscan.predict(data.begin(), data.end(), kFeatures), std::invalid_argument);
}

// Fitting on clean data and then calling predict or forward with a non-finite sample must throw too:
// the README lists `fit`, `forward` and `predict` of KMeans and KMedoids.
TEST(DegenerateInputTest, NonFiniteSamplesAreRejectedByPredictAndForward) {
#if FFCL_VALIDATE_INPUT != 1
    GTEST_SKIP() << "FFCL_VALIDATE_INPUT is off: non-finite input is a caller precondition";
#endif
    auto clean = std::vector<dType>{0.0f, 0.0f, 1.0f, 0.0f, 10.0f, 10.0f, 11.0f, 10.0f};

    auto kmeans = ffcl::KMeans<dType>(2);
    kmeans.fit(clean.begin(), clean.end(), kFeatures);

    auto kmedoids = ffcl::KMedoids<dType>(2);
    kmedoids.fit(clean.begin(), clean.end(), kFeatures);

    for (auto data : {samples_with_nan(), samples_with_infinity()}) {
        EXPECT_THROW(kmeans.predict(data.begin(), data.end(), kFeatures), std::invalid_argument);
        EXPECT_THROW(kmeans.forward(data.begin(), data.end(), kFeatures), std::invalid_argument);
        EXPECT_THROW(kmedoids.predict(data.begin(), data.end(), kFeatures), std::invalid_argument);
        EXPECT_THROW(kmedoids.forward(data.begin(), data.end(), kFeatures), std::invalid_argument);
    }
}

// The same contract in double precision, and for the tree path of DBSCAN (four features).
TEST(DegenerateInputTest, NonFiniteDoubleCoordinatesAreRejectedByEveryEntryPoint) {
#if FFCL_VALIDATE_INPUT != 1
    GTEST_SKIP() << "FFCL_VALIDATE_INPUT is off: non-finite input is a caller precondition";
#endif
    using DoubleIndexer = ffcl::datastruct::KDTree<IndicesIterator, std::vector<double>::iterator>;

    const auto nan = std::numeric_limits<double>::quiet_NaN();
    const auto inf = std::numeric_limits<double>::infinity();

    for (const auto bad : {nan, inf, -inf}) {
        // 4 samples x 4 features, one bad coordinate in the last sample
        auto data    = std::vector<double>{0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, bad};
        auto indices = make_indices(4);

        EXPECT_THROW(DoubleIndexer(indices.begin(), indices.end(), data.begin(), data.end(), 4), std::invalid_argument);

        auto dbscan = ffcl::DBSCAN<DoubleIndexer>();
        dbscan.set_options(typename ffcl::DBSCAN<DoubleIndexer>::Options().radius(0.5).min_samples(2));
        EXPECT_THROW(dbscan.predict(data.begin(), data.end(), 4), std::invalid_argument);

        auto kmeans = ffcl::KMeans<double>(2);
        EXPECT_THROW(kmeans.fit(data.begin(), data.end(), 4), std::invalid_argument);

        auto kmedoids = ffcl::KMedoids<double>(2);
        EXPECT_THROW(kmedoids.fit(data.begin(), data.end(), 4), std::invalid_argument);
    }
}

// A precomputed distance matrix built from non-finite samples would carry the NaN into a whole row and
// column, and KMedoids::fit(matrix) would swap on it: the matrix constructor rejects the samples, so no
// matrix (and no fit over one) ever holds a non-finite distance. A query point with a non-finite
// coordinate has no nearest neighbour: the k-NN and radius queries refuse it, singly and in a batch.
TEST(DegenerateInputTest, NonFiniteMatricesAndQueriesAreRejected) {
#if FFCL_VALIDATE_INPUT != 1
    GTEST_SKIP() << "FFCL_VALIDATE_INPUT is off: non-finite input is a caller precondition";
#endif
    using MatrixType = ffcl::datastruct::PairwiseDistanceMatrix<SamplesIterator>;

    for (auto data : {samples_with_nan(), samples_with_infinity()}) {
        EXPECT_THROW(MatrixType(data.begin(), data.end(), kFeatures), std::invalid_argument);
        EXPECT_THROW(MatrixType(std::make_tuple(data.begin(), data.end(), kFeatures)), std::invalid_argument);
    }
    auto clean    = std::vector<dType>{0.0f, 0.0f, 1.0f, 0.0f, 10.0f, 10.0f, 11.0f, 10.0f};
    auto indices  = make_indices(clean.size() / kFeatures);
    auto searcher = ffcl::search::SingleTreeTraverser<IndexerType>(build_tree(clean, indices));

    for (const auto bad : {std::numeric_limits<dType>::quiet_NaN(), std::numeric_limits<dType>::infinity()}) {
        auto query = std::vector<dType>{0.5f, bad};

        EXPECT_THROW(
            searcher(ffcl::search::buffer::Unsorted<SamplesIterator>(query.begin(), query.end(), std::size_t{2})),
            std::invalid_argument);

        auto ball_view = ffcl::datastruct::bounds::BallView(query.begin(), query.end(), 1.0f);
        using BallType = decltype(ball_view);
        EXPECT_THROW(searcher(ffcl::search::buffer::Unsorted<SamplesIterator, BallType>(std::move(ball_view))),
                     std::invalid_argument);

        auto batch = std::vector<ffcl::search::buffer::Unsorted<SamplesIterator>>{};
        batch.emplace_back(clean.begin(), clean.begin() + 2, std::size_t{2});
        batch.emplace_back(query.begin(), query.end(), std::size_t{2});
        EXPECT_THROW(searcher(std::move(batch)), std::invalid_argument);
    }
    // a finite query still works
    auto query  = std::vector<dType>{0.5f, 0.0f};
    auto buffer = searcher(ffcl::search::buffer::Unsorted<SamplesIterator>(query.begin(), query.end(), std::size_t{2}));
    EXPECT_EQ(buffer.size(), 2u);
}

// The validation must not reject finite extremes: the largest finite value, the smallest normal and a
// subnormal are data, not "non-finite".
TEST(DegenerateInputTest, FiniteExtremesAreAccepted) {
    const auto big       = std::numeric_limits<dType>::max();
    const auto tiny      = std::numeric_limits<dType>::min();
    const auto subnormal = std::numeric_limits<dType>::denorm_min();

    auto data    = std::vector<dType>{big, 0.0f, -big, 0.0f, tiny, subnormal, 0.0f, -subnormal};
    auto indices = make_indices(4);

    EXPECT_NO_THROW(build_tree(data, indices));
    // the grid cannot key an extent of 2 * FLT_MAX in cells of the radius: the tree path labels it
    EXPECT_EQ(run_dbscan(data, 0.5f, 1), (std::vector<std::size_t>{0, 0, 1, 1}));

    auto kmedoids = ffcl::KMedoids<dType>(2);
    EXPECT_NO_THROW(kmedoids.fit(data.begin(), data.end(), kFeatures));
}

// Integral features are ranked by the squared Manhattan distance in the feature type. Within the
// documented range (the squared Manhattan diameter of the samples fits in the type) the k-NN answer is
// exact; beyond it the tree refuses the samples instead of overflowing. The bound is a single pass over the
// root box in the constructor, not a per-distance check, and it is part of FFCL_VALIDATE_INPUT.
TEST(DegenerateInputTest, IntegralTreesRejectSamplesWhoseSquaredDistancesOverflow) {
    using IntSamplesIterator = std::vector<int>::iterator;
    using IntTree            = ffcl::datastruct::KDTree<IndicesIterator, IntSamplesIterator>;

    // Manhattan diameter 20000 + 26340 = 46340, the largest whose square fits in an int
    auto inside   = std::vector<int>{0, 0, 20000, 26340, 1, 1, 10000, 10000};
    auto indices  = make_indices(inside.size() / kFeatures);
    auto searcher = ffcl::search::SingleTreeTraverser<IntTree>(
        IntTree(indices.begin(), indices.end(), inside.begin(), inside.end(), kFeatures));
    const auto buffer = searcher(ffcl::search::buffer::Unsorted<IntSamplesIterator>(searcher.features_range_first(0),
                                                                                    searcher.features_range_last(0),
                                                                                    std::size_t{4}));
    ASSERT_EQ(buffer.size(), 4u);
    EXPECT_EQ(buffer.furthest_distance(), 46340);
    EXPECT_EQ(buffer.closest_distance(), 0);

#if FFCL_VALIDATE_INPUT == 1
    // one more unit of extent: 46341 squared does not fit
    auto outside = std::vector<int>{0, 0, 20000, 26341, 1, 1};
    indices      = make_indices(outside.size() / kFeatures);
    EXPECT_THROW(IntTree(indices.begin(), indices.end(), outside.begin(), outside.end(), kFeatures),
                 std::invalid_argument);

    // the extremes of the type: the extent itself does not fit in an int
    auto extremes = std::vector<int>{std::numeric_limits<int>::min(), 0, std::numeric_limits<int>::max(), 0};
    indices       = make_indices(extremes.size() / kFeatures);
    EXPECT_THROW(IntTree(indices.begin(), indices.end(), extremes.begin(), extremes.end(), kFeatures),
                 std::invalid_argument);
#else
    // With the check off, the squared diameter fitting in the feature type is the caller's precondition.
    // The in-range samples above are the documented contract; no out-of-range sample is built here.
#endif
}

// ------------------------------------------------------------------------------------------------
//  an all-noise cloud
// ------------------------------------------------------------------------------------------------

TEST(DegenerateInputTest, AllNoiseCloudProducesNoDBSCANCluster) {
    // 16 samples spread over a 100 x 100 square, radius 0.5: nothing is within reach of anything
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

    // HDBSCAN always partitions: it returns a label per sample, in range.
    expect_labels_in_range(run_hdbscan(data, 2), 16);

    auto kmeans = ffcl::KMeans<dType>(2);
    kmeans.fit(data.begin(), data.end(), kFeatures);
    expect_labels_in_range(kmeans.predict(data.begin(), data.end(), kFeatures), 16);

    auto kmedoids = ffcl::KMedoids<dType>(2);
    kmedoids.fit(data.begin(), data.end(), kFeatures);
    expect_labels_in_range(kmedoids.predict(data.begin(), data.end(), kFeatures), 16);
}

// ------------------------------------------------------------------------------------------------
//  policy: k larger than the sample count
// ------------------------------------------------------------------------------------------------

// KMedoids needs `k` distinct sample indices. Requesting more used to abort inside the random draw;
// it now throws before anything is allocated.
TEST(DegenerateInputTest, KMedoidsRejectsMoreMedoidsThanSamples) {
    auto data = std::vector<dType>{0.0f, 0.0f, 1.0f, 0.0f};

    auto kmedoids = ffcl::KMedoids<dType>(3);
    EXPECT_THROW(kmedoids.fit(data.begin(), data.end(), kFeatures), std::invalid_argument);
}

}  // namespace
