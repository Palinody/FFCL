#include <gtest/gtest.h>

#include "ffcl/hdbscan/HDBSCAN.hpp"

#include "base_fixtures/ClusteringFixtures.hpp"

#include <algorithm>
#include <cstddef>
#include <vector>

namespace {

using dType = float;

namespace Fixture = ffcl::fixtures;

// HDBSCAN with min_cluster_size 4 and k = 2 must recover the two squares as two clusters.
//
// k_nearest_neighbors counts the sample itself, so k = 2 is the distance to the nearest *other*
// sample; k = 1 would give all-zero core distances and reduce the tree to plain single linkage.
TEST(HDBSCANTest, RecoversTwoWellSeparatedSquares) {
    auto&      data       = Fixture::two_blobs();
    const auto n_features = std::size_t{2};

    auto indices = Fixture::make_indices(data.size() / n_features);
    auto indexer = Fixture::make_kdtree(data, indices, n_features);

    auto hdbscan = ffcl::HDBSCAN<decltype(indexer)>();
    hdbscan.set_options(
        ffcl::HDBSCAN<decltype(indexer)>::Options().k_nearest_neighbors(2).min_cluster_size(4).allow_single_cluster(
            true));

    const auto predictions = hdbscan.predict(std::move(indexer));

    ASSERT_EQ(predictions.size(), 8u);

    EXPECT_EQ(Fixture::count_clusters(predictions, std::size_t{0}), 2u);

    // both squares are internally consistent and distinct from each other
    EXPECT_EQ(predictions[0], predictions[1]);
    EXPECT_EQ(predictions[0], predictions[3]);
    EXPECT_EQ(predictions[4], predictions[5]);
    EXPECT_NE(predictions[0], predictions[4]);
}

// A min_cluster_size larger than the whole dataset cannot produce two clusters: the condensed tree
// has no split that big, so everything collapses to a single cluster when allowed.
TEST(HDBSCANTest, LargeMinClusterSizeCollapsesToSingleCluster) {
    auto&      data       = Fixture::two_blobs();
    const auto n_features = std::size_t{2};

    auto indices = Fixture::make_indices(data.size() / n_features);
    auto indexer = Fixture::make_kdtree(data, indices, n_features);

    auto hdbscan = ffcl::HDBSCAN<decltype(indexer)>();
    hdbscan.set_options(ffcl::HDBSCAN<decltype(indexer)>::Options()
                            .k_nearest_neighbors(2)
                            .min_cluster_size(data.size() / n_features + 1)
                            .allow_single_cluster(true));

    const auto predictions = hdbscan.predict(std::move(indexer));

    EXPECT_LE(Fixture::count_clusters(predictions, std::size_t{0}), 1u);
}

// The result must be a label per sample and must not depend on the index order beyond the label
// values themselves.
TEST(HDBSCANTest, ProducesOneLabelPerSampleDeterministically) {
    const auto n_features = std::size_t{2};

    auto first_run = [&] {
        auto& data    = Fixture::two_blobs();
        auto  indices = Fixture::make_indices(data.size() / n_features);
        auto  indexer = Fixture::make_kdtree(data, indices, n_features);

        auto hdbscan = ffcl::HDBSCAN<decltype(indexer)>();
        hdbscan.set_options(
            ffcl::HDBSCAN<decltype(indexer)>::Options().k_nearest_neighbors(2).min_cluster_size(4).allow_single_cluster(
                true));

        return hdbscan.predict(std::move(indexer));
    };

    const auto labels_a = first_run();
    const auto labels_b = first_run();

    EXPECT_EQ(labels_a.size(), 8u);
    EXPECT_EQ(labels_a, labels_b);
}

// The same data through a compile-time feature count gives the same partition (labels are compared as
// partitions: the fixture's tree is built with a randomised axis choice).
TEST(HDBSCANTest, StaticFeatureExtentGivesTheSamePartition) {
    const auto n_features = std::size_t{2};

    const auto run = [&]<std::size_t NFeatures>() {
        auto& data    = Fixture::two_blobs_with_outliers();
        auto  indices = Fixture::make_indices(data.size() / n_features);
        auto  indexer = Fixture::make_kdtree<NFeatures>(data, indices, n_features);

        static_assert(decltype(indexer)::kNFeatures == NFeatures);

        using HDBSCANType = ffcl::HDBSCAN<decltype(indexer)>;

        auto hdbscan = HDBSCANType();
        hdbscan.set_options(
            typename HDBSCANType::Options().k_nearest_neighbors(2).min_cluster_size(3).allow_single_cluster(true));

        return hdbscan.predict(std::move(indexer));
    };
    const auto dynamic_labels = run.template operator()<ffcl::dynamic_extent>();
    const auto static_labels  = run.template operator()<2>();

    ASSERT_EQ(dynamic_labels.size(), 10u);
    EXPECT_TRUE(Fixture::same_partition(dynamic_labels, static_labels));
}

// With `allow_single_cluster(false)` the root is never a cluster, also when it is a leaf. A hierarchy that
// never splits then leaves every sample as noise, as the reference implementation does.
TEST(HDBSCANTest, AllowSingleClusterFalseNeverReturnsTheRootAsACluster) {
    auto&      data       = Fixture::two_blobs();
    const auto n_features = std::size_t{2};

    auto indices = Fixture::make_indices(data.size() / n_features);
    auto indexer = Fixture::make_kdtree(data, indices, n_features);

    auto hdbscan = ffcl::HDBSCAN<decltype(indexer)>();
    hdbscan.set_options(ffcl::HDBSCAN<decltype(indexer)>::Options()
                            .k_nearest_neighbors(2)
                            .min_cluster_size(data.size() / n_features + 1)
                            .allow_single_cluster(false));

    const auto predictions = hdbscan.predict(std::move(indexer));

    ASSERT_EQ(predictions.size(), 8u);
    EXPECT_EQ(Fixture::count_clusters(predictions, std::size_t{0}), 0u);
    EXPECT_EQ(std::count(predictions.begin(), predictions.end(), std::size_t{0}), 8);
}

// The condensed tree's traversal order depends on the randomised tree build. Numbering the clusters by their
// smallest sample index makes the labels independent of that order: the cluster holding sample 0 is 1, the one
// holding sample 1 is 2, and so on.
TEST(HDBSCANTest, ClusterNumbersFollowTheSmallestSampleIndex) {
    const auto n_features = std::size_t{2};
    // three well separated clusters, interleaved in the sample order
    auto data = std::vector<dType>{
        // clang-format off
        0.0f, 0.0f,   10.0f, 0.0f,   0.0f, 10.0f,
        0.1f, 0.0f,   10.1f, 0.0f,   0.1f, 10.0f,
        0.0f, 0.1f,   10.0f, 0.1f,   0.0f, 10.1f,
        0.1f, 0.1f,   10.1f, 0.1f,   0.1f, 10.1f,
        // clang-format on
    };

    auto previous_labels = std::vector<std::size_t>{};

    for (std::size_t run = 0; run < 20; ++run) {
        auto indices = Fixture::make_indices(data.size() / n_features);
        auto indexer = Fixture::make_kdtree(data, indices, n_features);

        auto hdbscan = ffcl::HDBSCAN<decltype(indexer)>();
        hdbscan.set_options(
            ffcl::HDBSCAN<decltype(indexer)>::Options().k_nearest_neighbors(2).min_cluster_size(3).allow_single_cluster(
                true));

        const auto labels = hdbscan.predict(std::move(indexer));

        ASSERT_EQ(labels.size(), 12u);
        EXPECT_EQ(Fixture::count_clusters(labels, std::size_t{0}), 3u) << "run " << run;
        EXPECT_EQ(labels[0], 1u) << "run " << run;
        EXPECT_EQ(labels[1], 2u) << "run " << run;
        EXPECT_EQ(labels[2], 3u) << "run " << run;

        if (run != 0) {
            EXPECT_EQ(labels, previous_labels) << "run " << run;
        }
        previous_labels = labels;
    }
}

// With `allow_single_cluster` the root is the cluster, and it holds only the samples still in it when it
// splits: the isolated points that left the root before that stay noise instead of being absorbed.
TEST(HDBSCANTest, SingleClusterKeepsTheOutlierThatLeftTheRootFirst) {
    auto&      data       = Fixture::two_blobs_with_outliers();
    const auto n_features = std::size_t{2};

    auto indices = Fixture::make_indices(data.size() / n_features);
    auto indexer = Fixture::make_kdtree(data, indices, n_features);

    auto hdbscan = ffcl::HDBSCAN<decltype(indexer)>();
    hdbscan.set_options(
        ffcl::HDBSCAN<decltype(indexer)>::Options().k_nearest_neighbors(2).min_cluster_size(9).allow_single_cluster(
            true));

    const auto predictions = hdbscan.predict(std::move(indexer));

    ASSERT_EQ(predictions.size(), 10u);
    EXPECT_EQ(Fixture::count_clusters(predictions, std::size_t{0}), 1u);
    EXPECT_EQ(predictions[8], std::size_t{0}) << "the outlier on the left left the root before it split";
    for (std::size_t sample = 0; sample < 8; ++sample) {
        EXPECT_EQ(predictions[sample], predictions[0]) << "sample " << sample;
    }
}

}  // namespace
