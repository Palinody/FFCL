#include <gtest/gtest.h>
#include <algorithm>
#include <cstddef>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>
#include <tuple>

#include "ffcl/datastruct/tree/single_linkage_cluster_tree/SingleLinkageClusterTree.hpp"

#include "base_fixtures/ClusteringFixtures.hpp"

#include <vector>

namespace {

namespace fixtures = ffcl::fixtures;

using TestValueType = float;
using TestIndexType = std::size_t;

using SingleLinkageClusterTreeType = ffcl::datastruct::SingleLinkageClusterTree<TestIndexType, TestValueType>;

using Options = SingleLinkageClusterTreeType::Options;

// The default cut level is infinite, so no merge reaches it, and the single cluster at the top of
// the tree keeps every sample.
TEST(SingleLinkageClusterTreeTest, DefaultCutLevelYieldsASingleCluster) {
    auto tree = SingleLinkageClusterTreeType(fixtures::staircase_mst());

    const auto labels = tree.predict();

    ASSERT_EQ(labels.size(), 6u);
    EXPECT_EQ(fixtures::count_distinct_labels(labels), 1u);
}

// Cutting at the level of the pair merges splits the tree there: the two pairs become separate
// clusters and the bridge, which is above the cut, does not unite them.
TEST(SingleLinkageClusterTreeTest, CutLevelSeparatesThePairsBelowTheBridge) {
    auto tree = SingleLinkageClusterTreeType(fixtures::two_pairs_mst());

    tree.set_options(Options().cut_level(1.0F));

    const auto labels = tree.predict();

    ASSERT_EQ(labels.size(), 4u);
    EXPECT_EQ(labels[0], labels[1]) << "samples 0 and 1 are merged below the cut";
    EXPECT_EQ(labels[2], labels[3]) << "samples 2 and 3 are merged below the cut";
    EXPECT_NE(labels[0], labels[2]) << "the bridge is above the cut";
    EXPECT_EQ(fixtures::count_distinct_labels(labels), 2u);
}

// A cut anywhere between the pair merges and the bridge separates the pairs: the bridge is above it, the
// pair merges are not.
TEST(SingleLinkageClusterTreeTest, CutBetweenTheMergeLevelsSeparatesThePairs) {
    for (const float cut_level : {1.5F, 4.0F, 7.9F}) {
        auto tree = SingleLinkageClusterTreeType(fixtures::two_pairs_mst());

        tree.set_options(Options().cut_level(cut_level));

        const auto labels = tree.predict();

        ASSERT_EQ(labels.size(), 4u);
        EXPECT_EQ(labels[0], labels[1]) << "cut " << cut_level;
        EXPECT_EQ(labels[2], labels[3]) << "cut " << cut_level;
        EXPECT_NE(labels[0], labels[2]) << "cut " << cut_level;
    }
}

// Raising the cut to the bridge level keeps the bridge, so the same tree collapses back into one cluster. The
// cut level, not the tree, decides.
TEST(SingleLinkageClusterTreeTest, CutAtTheBridgeMergesThePairs) {
    for (const float cut_level : {8.0F, 9.0F}) {
        auto tree = SingleLinkageClusterTreeType(fixtures::two_pairs_mst());

        tree.set_options(Options().cut_level(cut_level));

        const auto labels = tree.predict();

        ASSERT_EQ(labels.size(), 4u);
        EXPECT_EQ(fixtures::count_distinct_labels(labels), 1u) << "cut " << cut_level;
    }
}

// A cluster with fewer samples than `min_cluster_size` is labelled as noise instead of being handed its own label:
// the cut at 1.5 leaves the 3-sample side and the 2-sample side as clusters, and at a minimum of 3 the 2-sample
// side is noise.
TEST(SingleLinkageClusterTreeTest, MinClusterSizeTurnsASmallClusterIntoNoise) {
    auto tree = SingleLinkageClusterTreeType(fixtures::lopsided_mst());

    tree.set_options(Options().cut_level(1.5F).min_cluster_size(3));

    const auto labels = tree.predict();

    ASSERT_EQ(labels.size(), 5u);
    EXPECT_EQ(labels[0], labels[1]);
    EXPECT_EQ(labels[1], labels[2]);
    EXPECT_NE(labels[0], 0u) << "the 3-sample side reaches min_cluster_size";
    EXPECT_EQ(labels[3], 0u) << "the 2-sample side is below min_cluster_size";
    EXPECT_EQ(labels[4], 0u) << "the 2-sample side is below min_cluster_size";
}

// 0 is the noise label, so a cluster must never be labelled 0, not even the one whose union-find
// representative is sample 0; the clusters are numbered 1, 2, ... by their smallest sample index. Before, the
// label was the representative itself, so with a cut below every merge sample 0 came out as noise.
TEST(SingleLinkageClusterTreeTest, ClustersAreNumberedFromOneByTheirSmallestSample) {
    auto tree = SingleLinkageClusterTreeType(fixtures::two_pairs_mst());

    tree.set_options(Options().cut_level(1.0F));
    EXPECT_EQ(tree.predict(), (std::vector<TestIndexType>{1, 1, 2, 2}));

    // below every merge, every sample is its own cluster
    tree.set_options(Options().cut_level(0.5F));
    EXPECT_EQ(tree.predict(), (std::vector<TestIndexType>{1, 2, 3, 4}));

    tree.set_options(Options());
    EXPECT_EQ(tree.predict(), (std::vector<TestIndexType>{1, 1, 1, 1}));

    // a cluster below min_cluster_size is noise; the others keep consecutive labels
    auto lopsided = SingleLinkageClusterTreeType(fixtures::lopsided_mst());
    lopsided.set_options(Options().cut_level(1.5F).min_cluster_size(3));
    EXPECT_EQ(lopsided.predict(), (std::vector<TestIndexType>{1, 1, 1, 0, 0}));
}

// The options can be handed to the constructor or set afterwards; both must give the same tree.
TEST(SingleLinkageClusterTreeTest, OptionsCanBeSetAtConstruction) {
    const auto options = Options().cut_level(1.0F).min_cluster_size(1);

    auto from_constructor = SingleLinkageClusterTreeType(fixtures::two_pairs_mst(), options);

    auto from_setter = SingleLinkageClusterTreeType(fixtures::two_pairs_mst());
    from_setter.set_options(options);

    EXPECT_TRUE(fixtures::same_partition(from_constructor.predict(), from_setter.predict()));
}

// A chain of merges at strictly increasing levels makes a single linkage tree as deep as it has samples. print and
// serialize walked it with one call per level and overflowed the call stack on such a tree; they keep their own
// stack, and the deepest leaf is still written.
TEST(SingleLinkageClusterTreeTest, PrintAndSerializeADeepTree) {
    constexpr std::size_t kSamples = std::size_t{1} << 18;

    auto edges = std::vector<std::tuple<std::size_t, std::size_t, float>>{};
    edges.reserve(kSamples - 1);
    for (std::size_t sample = 1; sample < kSamples; ++sample) {
        edges.emplace_back(sample - 1, sample, static_cast<float>(sample));
    }
    const auto tree = SingleLinkageClusterTreeType(fixtures::make_mst(std::move(edges)));

    testing::internal::CaptureStdout();
    tree.print();
    const auto printed = testing::internal::GetCapturedStdout();
    // one block per node, a node being a leaf or a merge
    EXPECT_EQ(static_cast<std::size_t>(std::count(printed.begin(), printed.end(), '\n')), 2 * (2 * kSamples - 1));

    const auto path = std::filesystem::temp_directory_path() / "ffcl_single_linkage_deep_tree.json";
    tree.serialize(path);
    auto       file       = std::ifstream(path);
    const auto serialized = std::string(std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>());
    file.close();
    std::filesystem::remove(path);

    EXPECT_EQ(static_cast<std::size_t>(std::count(serialized.begin(), serialized.end(), '{')), 2 * kSamples);
    EXPECT_EQ(std::count(serialized.begin(), serialized.end(), '{'),
              std::count(serialized.begin(), serialized.end(), '}'));
}

}  // namespace

int main(int argc, char** argv) {
    testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
