#include <gtest/gtest.h>
#include <algorithm>
#include <tuple>

#include "ffcl/datastruct/tree/condensed_cluster_tree/CondensedClusterTree.hpp"
#include "ffcl/datastruct/tree/single_linkage_cluster_tree/SingleLinkageClusterTree.hpp"

#include "base_fixtures/ClusteringFixtures.hpp"

#include <vector>

namespace {

namespace fixtures = ffcl::fixtures;

using TestValueType = float;
using TestIndexType = std::size_t;

using SingleLinkageClusterTreeType = ffcl::datastruct::SingleLinkageClusterTree<TestIndexType, TestValueType>;

// The condensed tree is built from a single linkage tree; the single linkage options do not change
// its shape, so they are left at their defaults here.
auto make_condensed_tree(const fixtures::MSTType&                                                             mst,
                         const ffcl::datastruct::CondensedClusterTree<TestIndexType, TestValueType>::Options& options) {
    auto single_linkage_tree = SingleLinkageClusterTreeType(mst);

    return ffcl::datastruct::CondensedClusterTree<TestIndexType, TestValueType>(single_linkage_tree.root(), options);
}

using CondensedOptions = ffcl::datastruct::CondensedClusterTree<TestIndexType, TestValueType>::Options;

// Both sides of the bridge hold enough samples to be their own cluster, so the bridge is a real split
// and the two pairs are separated. Labels start at 1; 0 means noise.
TEST(CondensedClusterTreeTest, TwoSeparatedPairsBecomeTwoClusters) {
    auto tree = make_condensed_tree(fixtures::two_pairs_mst(), CondensedOptions().min_cluster_size(2));

    const auto labels = tree.predict();

    ASSERT_EQ(labels.size(), 4u);
    EXPECT_EQ(labels[0], labels[1]);
    EXPECT_EQ(labels[2], labels[3]);
    EXPECT_NE(labels[0], labels[2]);
    EXPECT_EQ(fixtures::count_clusters(labels, TestIndexType{0}), 2u);
    EXPECT_EQ(fixtures::count_clusters(labels, TestIndexType{0}) * 2, labels.size()) << "no sample is left as noise";
}

// Raising the minimum cluster size above both sides leaves no split candidate, so the branch
// terminates at the root: the root becomes a leaf. With allow_single_cluster it keeps every sample in a
// single cluster; without it (the default) the root is never a cluster and every sample is noise.
TEST(CondensedClusterTreeTest, NoSplitCandidateCollapsesToASingleCluster) {
    for (const bool return_leaf_nodes : {false, true}) {
        auto tree = make_condensed_tree(
            fixtures::two_pairs_mst(),
            CondensedOptions().min_cluster_size(3).allow_single_cluster(true).return_leaf_nodes(return_leaf_nodes));

        const auto labels = tree.predict();

        ASSERT_EQ(labels.size(), 4u);
        EXPECT_EQ(fixtures::count_distinct_labels(labels), 1u);
        EXPECT_EQ(fixtures::count_clusters(labels, TestIndexType{0}), 1u);

        auto no_single_cluster =
            make_condensed_tree(fixtures::two_pairs_mst(),
                                CondensedOptions().min_cluster_size(3).return_leaf_nodes(return_leaf_nodes));

        EXPECT_EQ(no_single_cluster.predict(), std::vector<TestIndexType>(4, 0))
            << "return_leaf_nodes " << return_leaf_nodes;
    }
}

// `return_leaf_nodes` stops the build from running the stability selection. The condensed tree that
// comes out has the same shape, so it must recover the same partition.
TEST(CondensedClusterTreeTest, ReturnLeafNodesMatchesTheStabilitySelection) {
    const auto mst = fixtures::two_pairs_mst();

    auto with_selection = make_condensed_tree(mst, CondensedOptions().min_cluster_size(2));

    auto without_selection = make_condensed_tree(mst, CondensedOptions().min_cluster_size(2).return_leaf_nodes(true));

    EXPECT_TRUE(fixtures::same_partition(with_selection.predict(), without_selection.predict()));
}

// `min_cluster_size` decides which sides of a split count as clusters. The 3-sample side survives
// either way; the 2-sample side is a cluster at a minimum of 2 and stops being one at a minimum of 3,
// at which point no split candidate is left and the branch terminates at the root, a single cluster
// with allow_single_cluster.
TEST(CondensedClusterTreeTest, MinClusterSizeDecidesWhichSidesBecomeClusters) {
    const auto small_minimum = make_condensed_tree(fixtures::lopsided_mst(), CondensedOptions().min_cluster_size(2));

    const auto small_minimum_labels = small_minimum.predict();

    ASSERT_EQ(small_minimum_labels.size(), 5u);
    EXPECT_EQ(fixtures::count_clusters(small_minimum_labels, TestIndexType{0}), 2u);
    EXPECT_EQ(small_minimum_labels[0], small_minimum_labels[1]);
    EXPECT_EQ(small_minimum_labels[1], small_minimum_labels[2]);
    EXPECT_EQ(small_minimum_labels[3], small_minimum_labels[4]) << "the 2-sample side is its own cluster";
    EXPECT_NE(small_minimum_labels[2], small_minimum_labels[3]);

    const auto large_minimum = make_condensed_tree(fixtures::lopsided_mst(),
                                                   CondensedOptions().min_cluster_size(3).allow_single_cluster(true));

    const auto large_minimum_labels = large_minimum.predict();

    ASSERT_EQ(large_minimum_labels.size(), 5u);
    EXPECT_EQ(fixtures::count_clusters(large_minimum_labels, TestIndexType{0}), 1u)
        << "the 2-sample side is below the minimum and no longer splits";
}

// The root is the only stable cluster here. Its samples are the ones still in it when it splits, so the
// two runts that fall out of it earlier stay noise; they are not swallowed by the single cluster.
TEST(CondensedClusterTreeTest, SingleRootClusterExcludesTheRuntsThatFellOutOfIt) {
    auto tree = make_condensed_tree(fixtures::root_with_pruned_runts_mst(),
                                    CondensedOptions().min_cluster_size(4).allow_single_cluster(true));

    const auto labels = tree.predict();

    ASSERT_EQ(labels.size(), 12u);
    EXPECT_EQ(fixtures::count_clusters(labels, TestIndexType{0}), 1u);
    for (std::size_t sample = 0; sample < 10; ++sample) {
        EXPECT_NE(labels[sample], TestIndexType{0}) << "sample " << sample;
    }
    EXPECT_EQ(labels[10], TestIndexType{0}) << "the first runt left the root before it split";
    EXPECT_EQ(labels[11], TestIndexType{0}) << "the second runt left the root before it split";
}

// The same tree without `allow_single_cluster`: the root is not a cluster, so the two groups it splits
// into are, and the runts are noise either way.
TEST(CondensedClusterTreeTest, SingleRootClusterIsNotReturnedWhenItIsNotAllowed) {
    auto tree = make_condensed_tree(fixtures::root_with_pruned_runts_mst(), CondensedOptions().min_cluster_size(4));

    const auto labels = tree.predict();

    ASSERT_EQ(labels.size(), 12u);
    EXPECT_EQ(fixtures::count_clusters(labels, TestIndexType{0}), 2u);
    EXPECT_EQ(labels[0], labels[8]) << "the runt that joined the left group is in its cluster";
    EXPECT_EQ(labels[4], labels[9]) << "the runt that joined the right group is in its cluster";
    EXPECT_NE(labels[3], labels[4]);
    EXPECT_EQ(labels[10], TestIndexType{0});
    EXPECT_EQ(labels[11], TestIndexType{0});
}

// A chain of five samples merged at the same distance: the root's events are all at the same lambda value and no
// split reaches min_cluster_size 3. Every sample is still in the root at its last lambda value, so the single
// cluster holds all five, whichever tied merge the single linkage tree happens to take last.
TEST(CondensedClusterTreeTest, SingleRootClusterKeepsTheSamplesThatLeaveAtItsLastLambda) {
    const auto chain = fixtures::make_mst({{0, 1, 1.0F}, {1, 2, 1.0F}, {2, 3, 1.0F}, {3, 4, 1.0F}});

    auto tree = make_condensed_tree(chain, CondensedOptions().min_cluster_size(3).allow_single_cluster(true));

    EXPECT_EQ(tree.predict(), std::vector<TestIndexType>(5, 1));
}

// A merge at distance zero is at an infinite lambda value, and every positive distance, however small, is at its
// own finite one: the two pairs stay two clusters when the merges are scaled down to 1e-8 or are exact duplicates.
TEST(CondensedClusterTreeTest, TinyAndZeroMergeDistancesKeepTheirLambdaValue) {
    for (const float pair_level : {1.0F, 1e-8F, 0.0F}) {
        const auto mst = fixtures::make_mst({{1, 0, pair_level}, {2, 3, pair_level}, {1, 2, 8.0F}});

        auto tree = make_condensed_tree(mst, CondensedOptions().min_cluster_size(2).allow_single_cluster(true));

        EXPECT_EQ(tree.predict(), (std::vector<TestIndexType>{1, 1, 2, 2})) << "pair level " << pair_level;
    }
}

// The reference implementation labels a sample of a single root cluster when it left the root at the root's last
// lambda value or later. On the line r0 = -10, r1 = -2, A = {0, 1, 2}, B = {4, 5, 6}, r2 = 8, the runts r1 and r2
// merge at the same level, 2, as A and B, so they leave the root at its last lambda value: they belong to the
// cluster whatever the order the tied merges are taken in. r0 left earlier and stays noise.
TEST(CondensedClusterTreeTest, SingleRootClusterKeepsTheRuntsOfItsLastLambdaValue) {
    // samples 0 = r0, 1 = r1, 2-4 = A, 5-7 = B, 8 = r2
    auto tied_edges =
        std::vector<std::tuple<std::size_t, std::size_t, float>>{{1, 2, 2.0F}, {4, 5, 2.0F}, {7, 8, 2.0F}};
    std::sort(tied_edges.begin(), tied_edges.end());

    do {
        auto edges = std::vector<std::tuple<std::size_t, std::size_t, float>>{{2, 3, 1.0F},
                                                                              {3, 4, 1.0F},
                                                                              {5, 6, 1.0F},
                                                                              {6, 7, 1.0F}};
        edges.insert(edges.end(), tied_edges.begin(), tied_edges.end());
        edges.emplace_back(0, 1, 8.0F);

        auto tree = make_condensed_tree(fixtures::make_mst(edges),
                                        CondensedOptions().min_cluster_size(3).allow_single_cluster(true));

        EXPECT_EQ(tree.predict(), (std::vector<TestIndexType>{0, 1, 1, 1, 1, 1, 1, 1, 1}));
    } while (std::next_permutation(tied_edges.begin(), tied_edges.end()));
}

}  // namespace

int main(int argc, char** argv) {
    testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
