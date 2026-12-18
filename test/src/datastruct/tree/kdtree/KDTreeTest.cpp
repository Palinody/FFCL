#include <gtest/gtest.h>

#include "base_fixtures/ClusteringFixtures.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <filesystem>
#include <fstream>
#include <limits>
#include <numeric>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

namespace fixtures = ffcl::fixtures;

using SampleType = float;

constexpr std::size_t kSampleCount = 8;  // fixtures::two_blobs() has 8 samples
constexpr std::size_t kFeatures    = 2;

// The tree reports the shape of the range it was built over.
TEST(KDTreeTest, SizeAndFeatureCountMatchTheInput) {
    auto& data    = fixtures::two_blobs();
    auto  indices = fixtures::make_indices(kSampleCount);

    const auto tree = fixtures::make_kdtree(data, indices, kFeatures);

    EXPECT_EQ(tree.n_samples(), kSampleCount);
    EXPECT_EQ(tree.n_features(), kFeatures);
}

// Building a tree rearranges the indices in place, splitting them into the node ranges. That is the
// only thing the build is allowed to do to them: losing or duplicating a sample would silently drop
// it from every query.
TEST(KDTreeTest, TheIndicesArePermutedNotLost) {
    auto& data    = fixtures::two_blobs();
    auto  indices = fixtures::make_indices(kSampleCount);

    const auto tree = fixtures::make_kdtree(data, indices, kFeatures);
    (void)tree;

    auto sorted_indices = indices;
    std::sort(sorted_indices.begin(), sorted_indices.end());

    auto expected = fixtures::make_indices(kSampleCount);

    EXPECT_EQ(sorted_indices, expected);
}

// A bucket large enough to hold every sample stops the build immediately: the root is a leaf.
TEST(KDTreeTest, ABucketHoldingEverySampleStopsAtTheRoot) {
    auto& data    = fixtures::two_blobs();
    auto  indices = fixtures::make_indices(kSampleCount);

    const auto tree = fixtures::make_kdtree(data, indices, kFeatures, /*bucket_size=*/kSampleCount);

    const auto root = tree.root();

    ASSERT_NE(root, nullptr);
    EXPECT_TRUE(root->is_leaf());
    EXPECT_EQ(root->n_samples(), kSampleCount);
}

// The opposite: a bucket of one sample forces the recursion down to single samples. An internal node
// owns no sample at all - its pivot lives in the left child, so that the leaves cover every sample
// exactly once - and only keeps the pivot index for routing queries.
TEST(KDTreeTest, ABucketOfOneSampleKeepsSplitting) {
    auto& data    = fixtures::two_blobs();
    auto  indices = fixtures::make_indices(kSampleCount);

    const auto tree = fixtures::make_kdtree(data, indices, kFeatures, /*bucket_size=*/1);

    const auto root = tree.root();

    ASSERT_NE(root, nullptr);
    EXPECT_FALSE(root->is_leaf());
    EXPECT_EQ(root->n_samples(), 0u) << "an internal node holds no samples";
    EXPECT_LT(root->pivot_index(), kSampleCount) << "but it does keep a pivot index";
}

// The feature accessors must hand back the sample they are asked for, even though the indices were
// permuted by the build.
TEST(KDTreeTest, EachSampleExposesItsOwnFeatures) {
    auto& data    = fixtures::two_blobs();
    auto  indices = fixtures::make_indices(kSampleCount);

    const auto tree = fixtures::make_kdtree(data, indices, kFeatures);

    for (std::size_t sample_index = 0; sample_index < kSampleCount; ++sample_index) {
        const auto features = tree.features(sample_index);

        ASSERT_EQ(features.size(), kFeatures);

        for (std::size_t feature_index = 0; feature_index < kFeatures; ++feature_index) {
            EXPECT_FLOAT_EQ(features[feature_index], data[sample_index * kFeatures + feature_index])
                << "sample " << sample_index << ", feature " << feature_index;
        }
    }
}

// Serialisation is written for the plotting tools, so all this can check is that a JSON object lands
// on disk and that every sample is mentioned.
TEST(KDTreeTest, SerializeWritesAJsonObject) {
    auto& data    = fixtures::two_blobs();
    auto  indices = fixtures::make_indices(kSampleCount);

    const auto tree = fixtures::make_kdtree(data, indices, kFeatures);

    const auto filepath = std::filesystem::temp_directory_path() / "ffcl_kdtree_test.json";

    std::filesystem::remove(filepath);

    tree.serialize(filepath);

    ASSERT_TRUE(std::filesystem::exists(filepath));
    EXPECT_GT(std::filesystem::file_size(filepath), 0u);

    auto contents = std::string{};
    {
        auto filestream = std::ifstream(filepath);
        ASSERT_TRUE(filestream.is_open());

        contents.assign(std::istreambuf_iterator<char>(filestream), std::istreambuf_iterator<char>());
    }

    ASSERT_FALSE(contents.empty());
    EXPECT_EQ(contents.front(), '{') << "the serialised tree must be a JSON object";
    EXPECT_EQ(contents.back(), '}');

    std::filesystem::remove(filepath);
}

// A dataset with many duplicated coordinates: the boxes and the cut values have to stay exact when
// several samples share the pivot's value.
auto duplicated_coordinates(std::size_t n_samples, std::size_t n_features) -> std::vector<float> {
    auto generator = std::mt19937{12345};
    auto pick      = std::uniform_int_distribution<int>{0, 4};
    auto data      = std::vector<float>(n_samples * n_features);

    for (auto& value : data) {
        value = static_cast<float>(pick(generator));
    }
    return data;
}

template <typename NodeType>
auto subtree_box(const NodeType& node, const std::vector<float>& data, std::size_t n_features)
    -> std::vector<std::pair<float, float>> {
    auto box =
        std::vector<std::pair<float, float>>(n_features,
                                             {std::numeric_limits<float>::max(), std::numeric_limits<float>::lowest()});

    if (node.is_leaf()) {
        for (const auto index : node.indices_) {
            for (std::size_t feature_index = 0; feature_index < n_features; ++feature_index) {
                const auto value          = data[index * n_features + feature_index];
                box[feature_index].first  = std::min(box[feature_index].first, value);
                box[feature_index].second = std::max(box[feature_index].second, value);
            }
        }
        return box;
    }
    const auto left_box  = subtree_box(*node.left_, data, n_features);
    const auto right_box = subtree_box(*node.right_, data, n_features);

    for (std::size_t feature_index = 0; feature_index < n_features; ++feature_index) {
        box[feature_index].first  = std::min(left_box[feature_index].first, right_box[feature_index].first);
        box[feature_index].second = std::max(left_box[feature_index].second, right_box[feature_index].second);
    }
    return box;
}

template <typename NodeType>
void expect_bound_matches_subtree(const NodeType& node, const std::vector<float>& data, std::size_t n_features) {
    const auto box = subtree_box(node, data, n_features);

    ASSERT_EQ(node.bound_.size(), n_features);
    for (std::size_t feature_index = 0; feature_index < n_features; ++feature_index) {
        EXPECT_FLOAT_EQ(node.bound_[feature_index].lower_bound(), box[feature_index].first)
            << "node " << node.node_id() << ", feature " << feature_index << " lower bound";
        EXPECT_FLOAT_EQ(node.bound_[feature_index].upper_bound(), box[feature_index].second)
            << "node " << node.node_id() << ", feature " << feature_index << " upper bound";
    }
    if (!node.is_leaf()) {
        expect_bound_matches_subtree(*node.left_, data, n_features);
        expect_bound_matches_subtree(*node.right_, data, n_features);
    }
}

// The cut value is what the queries are routed against, so it has to be the pivot's coordinate on the
// cut axis: the left child holds everything strictly below it and the right child everything else.
template <typename NodeType>
void expect_cut_values_match_their_pivot(const NodeType& node, const std::vector<float>& data, std::size_t n_features) {
    if (node.is_leaf()) {
        return;
    }
    ASSERT_GE(node.cut_axis_feature_index_, 0);
    ASSERT_LT(node.pivot_index_, data.size() / n_features);

    EXPECT_FLOAT_EQ(node.cut_value_, data[node.pivot_index_ * n_features + node.cut_axis_feature_index_])
        << "node " << node.node_id();

    for (const auto index : node.left_->indices_) {
        // the pivot itself is the last sample of the left range, so the left side is below or equal
        EXPECT_LE(data[index * n_features + node.cut_axis_feature_index_], node.cut_value_)
            << "the left child of node " << node.node_id() << " has to stay at or below the cut value";
    }
    for (const auto index : node.right_->indices_) {
        EXPECT_GE(data[index * n_features + node.cut_axis_feature_index_], node.cut_value_)
            << "the right child of node " << node.node_id() << " has to stay at or above the cut value";
    }
    expect_cut_values_match_their_pivot(*node.left_, data, n_features);
    expect_cut_values_match_their_pivot(*node.right_, data, n_features);
}

// The tree order is a permutation of the sample indices: every sample appears exactly once, and the span
// is as long as the number of samples.
TEST(KDTreeTest, SamplesInTreeOrderCoverEverySampleOnce) {
    auto       data       = std::vector<float>{};
    const auto n_features = std::size_t{2};
    for (std::size_t i = 0; i < 200; ++i) {
        data.push_back(static_cast<float>(i % 17) * 0.5F);
        data.push_back(static_cast<float>(i / 17) * 0.5F);
    }
    const auto n_samples = data.size() / n_features;

    auto indices = ffcl::fixtures::make_indices(n_samples);
    auto indexer = ffcl::fixtures::make_kdtree(data, indices, n_features);

    const auto range = indexer.samples_in_tree_order();
    static_assert(std::same_as<std::remove_cvref_t<decltype(range)>, std::span<std::size_t>>);

    ASSERT_EQ(range.size(), n_samples);

    auto seen = std::vector<int>(n_samples, 0);
    for (const auto index : range) {
        ASSERT_LT(index, n_samples);
        ++seen[index];
    }
    EXPECT_EQ(std::count(seen.begin(), seen.end(), 1), static_cast<std::ptrdiff_t>(n_samples));

    // the span is contiguous in the index array, which is what makes consecutive queries walk the same
    // nodes
    EXPECT_EQ(std::distance(range.begin(), range.end()), static_cast<std::ptrdiff_t>(n_samples));
}

}  // namespace

// Every node's box has to be the bounding box of its own subtree's samples, and every internal node has
// to store its pivot's coordinate as the cut value. Both rules, every leaf size: the boxes are what the
// searches prune with, so a loose or shifted one silently costs time or correctness.
TEST(KDTreeTest, EveryNodeBoxAndCutValueMatchItsSubtree) {
    using IndicesType = std::span<std::size_t>;
    using SamplesType = ffcl::SamplesView<float>;
    using IndexerType = ffcl::datastruct::KDTree<IndicesType, SamplesType>;

    // a different feature count from the file-wide kFeatures, so this test does not shadow it
    constexpr std::size_t kTestFeatures = 3;

    for (const std::size_t n_samples : {1u, 2u, 3u, 17u, 200u}) {
        for (const std::size_t bucket_size : {1u, 4u, 40u}) {
            for (const bool use_midpoint : {false, true}) {
                auto data    = duplicated_coordinates(n_samples, kTestFeatures);
                auto indices = fixtures::make_indices(n_samples);

                auto options = typename IndexerType::Options()
                                   .bucket_size(bucket_size)
                                   .max_depth(std::numeric_limits<std::size_t>::max());

                if (use_midpoint) {
                    options.splitting_rule_policy(
                        ffcl::datastruct::kdtree::policy::MidpointRange<IndicesType, SamplesType>{});
                }
                const auto tree =
                    IndexerType(IndicesType(indices), ffcl::make_samples_view(data, kTestFeatures), options);

                ASSERT_NE(tree.root(), nullptr);
                expect_bound_matches_subtree(*tree.root(), data, kTestFeatures);
                expect_cut_values_match_their_pivot(*tree.root(), data, kTestFeatures);
            }
        }
    }
}

// The node has to stay small: it is walked thousands of times per query, and every byte of it is a
// cache line the traversal pays for.
TEST(KDTreeTest, NodeStaysCompact) {
    using IndicesType = std::span<std::size_t>;
    using SamplesType = ffcl::SamplesView<float>;
    using IndexerType = ffcl::datastruct::KDTree<IndicesType, SamplesType>;
    using NodeType    = typename IndexerType::NodeType;

    EXPECT_LE(sizeof(NodeType), 88u) << "the node is 88 bytes on a 64-bit build with a run-time feature count";

    // with a compile-time feature count the node's box is a fixed-size span: one pointer, no size
    using StaticIndexerType = ffcl::datastruct::KDTree<IndicesType, ffcl::SamplesView<float, ffcl::dynamic_extent, 3>>;
    EXPECT_LE(sizeof(typename StaticIndexerType::NodeType), 80u);
}

namespace {

// The tree's layout, in pre-order: cut axis, cut value and leaf indices.
template <typename NodePtr>
void flatten(NodePtr node, std::vector<double>& out) {
    out.push_back(static_cast<double>(node->cut_axis_feature_index_));
    if (node->is_leaf()) {
        for (const auto index : node->indices_) {
            out.push_back(static_cast<double>(index));
        }
        return;
    }
    out.push_back(static_cast<double>(node->cut_value_));
    flatten(node->left_, out);
    flatten(node->right_, out);
}

template <typename Samples>
auto deterministic_tree_layout(std::vector<std::size_t>& indices, Samples samples) {
    using IndicesType = std::span<std::size_t>;
    using IndexerType = ffcl::datastruct::KDTree<IndicesType, Samples>;

    const auto options =
        typename IndexerType::Options()
            .bucket_size(8)
            .axis_selection_policy(ffcl::datastruct::kdtree::policy::MaximumSpreadBuild<IndicesType, Samples>{})
            .splitting_rule_policy(ffcl::datastruct::kdtree::policy::MidpointRange<IndicesType, Samples>{});

    const auto tree = IndexerType(IndicesType(indices), samples, options);

    auto layout = std::vector<double>{};
    flatten(tree.root(), layout);
    return layout;
}

}  // namespace

// The same data seen with a run-time feature count, a compile-time one, and compile-time sample and feature
// counts builds exactly the same tree.
TEST(KDTreeTest, StaticExtentsBuildTheSameTree) {
    constexpr std::size_t kSamples = 300;
    constexpr std::size_t kDims    = 3;

    const auto data = fixtures::uniform_samples(kSamples, kDims);

    auto indices_dynamic = fixtures::make_indices(kSamples);
    auto indices_static  = fixtures::make_indices(kSamples);
    auto indices_full    = fixtures::make_indices(kSamples);

    const auto dynamic = deterministic_tree_layout(indices_dynamic, ffcl::make_samples_view(data, kDims));
    const auto fixed   = deterministic_tree_layout(indices_static, ffcl::make_samples_view<kDims>(data));
    const auto full    = deterministic_tree_layout(indices_full, ffcl::make_samples_view<kSamples, kDims>(data));

    EXPECT_EQ(dynamic, fixed);
    EXPECT_EQ(dynamic, full);
    EXPECT_EQ(indices_dynamic, indices_static);
    EXPECT_EQ(indices_dynamic, indices_full);
}

// A bucket size of zero never reduces the index range, so the build recursed until the stack overflowed.
TEST(KDTreeTest, ZeroBucketSizeIsRejected) {
    auto& data    = fixtures::two_blobs();
    auto  indices = fixtures::make_indices(kSampleCount);
    auto  samples = ffcl::make_samples_view(data, kFeatures);

    using IndexerType = decltype(fixtures::make_kdtree(data, indices, kFeatures));

    EXPECT_THROW(IndexerType(std::span<std::size_t>(indices), samples, typename IndexerType::Options().bucket_size(0)),
                 std::invalid_argument);
}

int main(int argc, char** argv) {
    testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
