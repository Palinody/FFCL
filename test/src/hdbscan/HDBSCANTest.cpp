#include <gtest/gtest.h>

#include "ffcl/hdbscan/HDBSCAN.hpp"

#include "base_fixtures/ClusteringFixtures.hpp"
#include "base_fixtures/Oracles.hpp"

#include <algorithm>
#include <cstddef>
#include <limits>
#include <stdexcept>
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

// Every sample is a vertex of the spanning tree, so a tree over a subset of its samples view cannot connect
// the others. Boruvka used to give up with "the samples are not finite" for finite samples; both traversers
// now refuse the tree for what it is.
TEST(HDBSCANTest, ATreeOverASubsetOfItsSamplesIsRefused) {
    auto&      data       = Fixture::two_blobs();
    const auto n_features = std::size_t{2};
    auto       indices    = Fixture::make_indices(data.size() / n_features - 2);

    {
        auto indexer = Fixture::make_kdtree(data, indices, n_features);
        using Tree   = decltype(indexer);
        auto hdbscan = ffcl::HDBSCAN<Tree>(typename ffcl::HDBSCAN<Tree>::Options().min_cluster_size(2));
        EXPECT_THROW(hdbscan.predict(std::move(indexer)), std::invalid_argument);
    }
    {
        auto indexer = Fixture::make_kdtree(data, indices, n_features);
        using Tree   = decltype(indexer);
        auto hdbscan = ffcl::HDBSCAN<Tree, ffcl::search::SingleTreeTraverser<Tree>>(
            typename ffcl::HDBSCAN<Tree, ffcl::search::SingleTreeTraverser<Tree>>::Options().min_cluster_size(2));
        EXPECT_THROW(hdbscan.predict(std::move(indexer)), std::invalid_argument);
    }
}

// Finite samples whose squared distances overflow the feature type leave Boruvka without a finite edge between
// the two ends. The "no edge found" sentinel, whose endpoints are SIZE_MAX, used to be stored as a component's
// edge anyway: the dual-tree path indexed its arrays with that endpoint and the single-tree path merged it, two
// heap buffer overflows. Both now report the input instead. A chain whose neighbours stay within range still
// gets its hierarchy: only the far pairs overflow there.
TEST(HDBSCANTest, SquaredDistancesThatOverflowAreReportedNotRead) {
    const auto maximum = std::numeric_limits<dType>::max();
    auto       data    = std::vector<dType>{-maximum, maximum, -maximum, maximum, 0.5f * maximum, -0.5f * maximum};
    auto       chain   = std::vector<dType>{0.0f, 1.0e19f, 2.0e19f, 3.0e19f, 3.1e19f, 3.2e19f};
    auto       indices = Fixture::make_indices(data.size());

    for (const std::size_t k_nearest_neighbors : {1, 2}) {
        {
            auto indexer = Fixture::make_kdtree(data, indices, 1, /*bucket_size=*/1);
            using Tree   = decltype(indexer);
            auto hdbscan = ffcl::HDBSCAN<Tree>(
                typename ffcl::HDBSCAN<Tree>::Options().min_cluster_size(2).k_nearest_neighbors(k_nearest_neighbors));
            EXPECT_THROW(hdbscan.predict(std::move(indexer)), std::runtime_error)
                << "dual tree, k " << k_nearest_neighbors;

            auto chain_tree = Fixture::make_kdtree(chain, indices, 1, /*bucket_size=*/1);
            EXPECT_EQ(hdbscan.predict(std::move(chain_tree)).size(), chain.size())
                << "dual tree, k " << k_nearest_neighbors;
        }
        {
            auto indexer        = Fixture::make_kdtree(data, indices, 1, /*bucket_size=*/1);
            using Tree          = decltype(indexer);
            using SingleHDBSCAN = ffcl::HDBSCAN<Tree, ffcl::search::SingleTreeTraverser<Tree>>;
            auto hdbscan        = SingleHDBSCAN(
                typename SingleHDBSCAN::Options().min_cluster_size(2).k_nearest_neighbors(k_nearest_neighbors));
            EXPECT_THROW(hdbscan.predict(std::move(indexer)), std::runtime_error)
                << "single tree, k " << k_nearest_neighbors;

            auto chain_tree = Fixture::make_kdtree(chain, indices, 1, /*bucket_size=*/1);
            EXPECT_EQ(hdbscan.predict(std::move(chain_tree)).size(), chain.size())
                << "single tree, k " << k_nearest_neighbors;
        }
    }
}

// Runs the default (dual-tree) and the single-tree HDBSCAN and checks they agree.
template <typename T>
auto hdbscan_labels(std::vector<T>& data,
                    std::size_t     n_features,
                    std::size_t     k_nearest_neighbors,
                    std::size_t     min_cluster_size,
                    bool            allow_single_cluster,
                    bool            return_leaf_nodes = false) -> std::vector<std::size_t> {
    auto indices = Fixture::make_indices(data.size() / n_features);
    auto dual    = [&] {
        auto indexer = Fixture::make_kdtree(data, indices, n_features);
        using Tree   = decltype(indexer);
        return ffcl::HDBSCAN<Tree>(typename ffcl::HDBSCAN<Tree>::Options()
                                       .k_nearest_neighbors(k_nearest_neighbors)
                                       .min_cluster_size(min_cluster_size)
                                       .allow_single_cluster(allow_single_cluster)
                                       .return_leaf_nodes(return_leaf_nodes))
            .predict(std::move(indexer));
    }();
    auto single = [&] {
        auto indexer = Fixture::make_kdtree(data, indices, n_features);
        using Tree   = decltype(indexer);
        using Single = ffcl::HDBSCAN<Tree, ffcl::search::SingleTreeTraverser<Tree>>;
        return Single(typename Single::Options()
                          .k_nearest_neighbors(k_nearest_neighbors)
                          .min_cluster_size(min_cluster_size)
                          .allow_single_cluster(allow_single_cluster)
                          .return_leaf_nodes(return_leaf_nodes))
            .predict(std::move(indexer));
    }();
    EXPECT_EQ(dual, single);
    return dual;
}

// Duplicate samples merge at distance zero, which the reference implementation scores as lambda = infinity: a
// cluster of duplicates is infinitely stable. The condensed tree used to turn a zero level into lambda = 0, so
// the duplicates looked like the least stable clusters and their parent was selected instead: {B, C} below came
// out as one cluster.
TEST(HDBSCANTest, DuplicateSamplesAreTheMostStableClusters) {
    // A = three copies of 0, B = five copies of 10, C = two copies of 13, interleaved in the sample order
    auto data = std::vector<dType>{10.0f, 0.0f, 13.0f, 10.0f, 0.0f, 10.0f, 13.0f, 10.0f, 0.0f, 10.0f};

    const auto labels = hdbscan_labels(data, 1, /*k_nearest_neighbors=*/1, /*min_cluster_size=*/2, false);

    EXPECT_EQ(labels, (std::vector<std::size_t>{1, 2, 3, 1, 2, 1, 3, 1, 2, 1}));
}

// The hierarchy only depends on the ratios of the distances, so scaling the samples must not change the
// clusters. A level below the float epsilon used to count as zero and give lambda = 0, so the same data at a
// scale of 1e-9 lost every cluster.
TEST(HDBSCANTest, ScalingTheSamplesKeepsTheClusters) {
    for (const bool allow_single_cluster : {false, true}) {
        auto       data = Fixture::two_blobs_with_outliers();
        const auto expected =
            hdbscan_labels(data, 2, /*k_nearest_neighbors=*/2, /*min_cluster_size=*/3, allow_single_cluster);
        ASSERT_EQ(Fixture::count_clusters(expected, std::size_t{0}), 2u);

        for (const auto scale : {1.0e-9f, 1.0e-15f, 1.0e9f}) {
            auto scaled = data;
            for (auto& value : scaled) {
                value *= scale;
            }
            EXPECT_EQ(hdbscan_labels(scaled, 2, 2, 3, allow_single_cluster), expected)
                << "scale " << scale << ", allow_single_cluster " << allow_single_cluster;
        }
    }
}

// The same rule through the whole pipeline: with `allow_single_cluster` the root's samples are those that leave
// it at its last lambda value or later. The runts r1 and r2 are as far from A and B as A is from B, so they stay;
// r0 left earlier and is noise. The three merges at that distance tie, and whether r1 and r2 fall out of the root
// before its split depends on the order Boruvka takes them in: CondensedClusterTreeTest pins the rule over every
// order, this checks the end result.
TEST(HDBSCANTest, SingleClusterKeepsTheRuntsThatLeaveAtItsLastLambdaValue) {
    // r0, r1, A, B, r2 as in CondensedClusterTreeTest, in a shuffled sample order
    auto data = std::vector<dType>{4.0f, -2.0f, 0.0f, 8.0f, 5.0f, -10.0f, 1.0f, 6.0f, 2.0f};

    const auto labels = hdbscan_labels(data, 1, /*k_nearest_neighbors=*/1, /*min_cluster_size=*/3, true);

    EXPECT_EQ(labels, (std::vector<std::size_t>{1, 1, 1, 1, 1, 0, 1, 1, 1}));
}

// Five samples 1 apart, min_cluster_size 3: no split reaches the minimum, so the root is also the only leaf. With
// allow_single_cluster FFCL returns it as the single cluster in both selection modes. This is a documented
// departure: the reference HDBSCAN (scikit-learn 1.7.2) returns all noise in the leaf mode, whatever
// allow_single_cluster says. Without allow_single_cluster every sample is noise in both, as in the reference.
TEST(HDBSCANTest, LeafModeReturnsAnUnsplitRootAsTheSingleCluster) {
    auto data = std::vector<dType>{0.0f, 1.0f, 2.0f, 3.0f, 4.0f};

    for (const bool return_leaf_nodes : {false, true}) {
        EXPECT_EQ(hdbscan_labels(data, 1, 1, 3, /*allow_single_cluster=*/true, return_leaf_nodes),
                  (std::vector<std::size_t>(5, 1)))
            << "leaf mode " << return_leaf_nodes;
        EXPECT_EQ(hdbscan_labels(data, 1, 1, 3, /*allow_single_cluster=*/false, return_leaf_nodes),
                  (std::vector<std::size_t>(5, 0)))
            << "leaf mode " << return_leaf_nodes;
    }
}

// Pairs of samples on a line, each pair further from the next than the previous one: the single linkage tree is a
// chain as deep as there are pairs, and so is the condensed tree, each split peeling one pair off. The condensed
// tree build, its stability selection and the labelling walks recursed once per level and overflowed the call
// stack (from 2^15 pairs under ASan, from 2^19 in an optimised build); they keep their own stacks now.
TEST(HDBSCANTest, AHierarchyAsDeepAsItHasSamplesDoesNotOverflowTheStack) {
    constexpr std::size_t kPairs = std::size_t{1} << 16;

    auto data     = std::vector<double>{};
    auto position = 0.0;
    data.reserve(2 * kPairs);
    for (std::size_t pair = 0; pair < kPairs; ++pair) {
        data.push_back(position);
        data.push_back(position + 0.5);
        position += 1.5 + static_cast<double>(pair) / static_cast<double>(kPairs);
    }
    auto indices = Fixture::make_indices(data.size());

    for (const bool allow_single_cluster : {false, true}) {
        auto indexer = Fixture::make_kdtree(data, indices, 1);
        using Tree   = decltype(indexer);
        auto hdbscan = ffcl::HDBSCAN<Tree>(
            typename ffcl::HDBSCAN<Tree>::Options().k_nearest_neighbors(1).min_cluster_size(2).allow_single_cluster(
                allow_single_cluster));

        const auto labels = hdbscan.predict(std::move(indexer));

        ASSERT_EQ(labels.size(), data.size());
        // the two samples of a pair are closer to each other than to anything else, so they always share a label
        for (std::size_t pair = 0; pair < kPairs; ++pair) {
            ASSERT_EQ(labels[2 * pair], labels[2 * pair + 1]) << "pair " << pair;
        }
        EXPECT_GT(Fixture::count_clusters(labels, std::size_t{0}), 0u);
    }
}

// HDBSCAN against the reference definition (ffcl::oracles::hdbscan, written after the reference implementation's
// condensed tree, selection and labelling) on data without tied distances: uniform reals, 1 to 4 features, every
// min_cluster_size from 2 to 8, allow_single_cluster on and off, excess-of-mass and leaf selection. k is 1: a
// larger k ties mutual reachability distances to the core distances, and with tied merges the single linkage
// tree, in the reference implementation as here, depends on the order they are taken in.
TEST(HDBSCANTest, MatchesTheReferenceDefinitionOnDataWithoutTies) {
    auto generator = ffcl::oracles::SplitMix64(4321);

    for (std::size_t trial = 0; trial < 120; ++trial) {
        const auto n_features       = static_cast<std::size_t>(1 + generator.below(4));
        const auto n_samples        = static_cast<std::size_t>(2 + generator.below(70));
        const auto min_cluster_size = static_cast<std::size_t>(2 + generator.below(7));
        auto       data             = ffcl::oracles::uniform_reals<double>(n_samples, n_features, 100 + trial);

        for (const bool allow_single_cluster : {false, true}) {
            for (const bool leaf_selection : {false, true}) {
                const auto expected =
                    ffcl::oracles::hdbscan(data, n_features, 1, min_cluster_size, allow_single_cluster, leaf_selection);
                EXPECT_EQ(hdbscan_labels(data, n_features, 1, min_cluster_size, allow_single_cluster, leaf_selection),
                          expected)
                    << "trial " << trial << ": " << n_samples << " samples, " << n_features
                    << " features, min_cluster_size " << min_cluster_size << ", allow_single_cluster "
                    << allow_single_cluster << ", leaf " << leaf_selection;
            }
        }
    }
}

}  // namespace
