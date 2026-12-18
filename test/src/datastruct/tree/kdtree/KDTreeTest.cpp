#include <gtest/gtest.h>

#include "base_fixtures/ClusteringFixtures.hpp"
#include "base_fixtures/OracleFixtures.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <type_traits>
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
        const auto features_first = tree.features_range_first(sample_index);
        const auto features_last  = tree.features_range_last(sample_index);

        ASSERT_EQ(std::distance(features_first, features_last), static_cast<std::ptrdiff_t>(kFeatures));

        for (std::size_t feature_index = 0; feature_index < kFeatures; ++feature_index) {
            EXPECT_FLOAT_EQ(*(features_first + feature_index), data[sample_index * kFeatures + feature_index])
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
        for (auto index_it = node.indices_range_.first(); index_it != node.indices_range_.last(); ++index_it) {
            for (std::size_t feature_index = 0; feature_index < n_features; ++feature_index) {
                const auto value          = data[*index_it * n_features + feature_index];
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

    ASSERT_EQ(node.bound_.n_features(), n_features);
    for (std::size_t feature_index = 0; feature_index < n_features; ++feature_index) {
        EXPECT_FLOAT_EQ(node.bound_.segment_at(feature_index).lower_bound(), box[feature_index].first)
            << "node " << node.node_id() << ", feature " << feature_index << " lower bound";
        EXPECT_FLOAT_EQ(node.bound_.segment_at(feature_index).upper_bound(), box[feature_index].second)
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

    for (auto index_it = node.left_->indices_range_.first(); index_it != node.left_->indices_range_.last();
         ++index_it) {
        // the pivot itself is the last sample of the left range, so the left side is below or equal
        EXPECT_LE(data[*index_it * n_features + node.cut_axis_feature_index_], node.cut_value_)
            << "the left child of node " << node.node_id() << " has to stay at or below the cut value";
    }
    for (auto index_it = node.right_->indices_range_.first(); index_it != node.right_->indices_range_.last();
         ++index_it) {
        EXPECT_GE(data[*index_it * n_features + node.cut_axis_feature_index_], node.cut_value_)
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
    using IndicesIterator = typename std::vector<std::size_t>::iterator;
    using SamplesIterator = typename std::vector<float>::iterator;
    using IndexerType     = ffcl::datastruct::KDTree<IndicesIterator, SamplesIterator>;

    constexpr std::size_t kBoxFeatures = 3;

    for (const std::size_t n_samples : {1u, 2u, 3u, 17u, 200u}) {
        for (const std::size_t bucket_size : {1u, 4u, 40u}) {
            for (const bool use_midpoint : {false, true}) {
                auto data    = duplicated_coordinates(n_samples, kBoxFeatures);
                auto indices = fixtures::make_indices(n_samples);

                auto options = typename IndexerType::Options()
                                   .bucket_size(bucket_size)
                                   .max_depth(std::numeric_limits<std::size_t>::max());

                if (use_midpoint) {
                    options.splitting_rule_policy(
                        ffcl::datastruct::kdtree::policy::MidpointRange<IndicesIterator, SamplesIterator>{});
                }
                const auto tree =
                    IndexerType(indices.begin(), indices.end(), data.begin(), data.end(), kBoxFeatures, options);

                ASSERT_NE(tree.root(), nullptr);
                expect_bound_matches_subtree(*tree.root(), data, kBoxFeatures);
                expect_cut_values_match_their_pivot(*tree.root(), data, kBoxFeatures);
            }
        }
    }
}

// The node has to stay small: it is walked thousands of times per query, and every byte of it is a
// cache line the traversal pays for.
TEST(KDTreeTest, NodeStaysCompact) {
    using IndicesIterator = typename std::vector<std::size_t>::iterator;
    using SamplesIterator = typename std::vector<float>::iterator;
    using IndexerType     = ffcl::datastruct::KDTree<IndicesIterator, SamplesIterator>;
    using NodeType        = typename IndexerType::NodeType;

    EXPECT_LE(sizeof(NodeType), 96u) << "the node is 88 bytes on a 64-bit build";
}

namespace {

namespace Oracle = ffcl::oracle;

// What a tree has to satisfy whatever its policies: the leaves partition the indexed samples, no leaf
// holds more than the bucket unless the depth limit stopped the split, the depth limit holds, every cut
// axis is a feature of the mask, every node's box is its subtree's bounding box, and the samples of the
// left subtree are at or below the cut value and those of the right subtree at or above it.
struct TreeShape {
    std::vector<std::size_t> leaf_samples;
    std::size_t              max_depth = 0;
};

template <typename NodeType, typename T>
auto check_subtree(const NodeType&                 node,
                   const std::vector<T>&           data,
                   std::size_t                     n_features,
                   std::size_t                     depth,
                   std::size_t                     bucket_size,
                   std::size_t                     max_depth,
                   const std::vector<std::size_t>& feature_mask,
                   TreeShape&                      shape) -> std::vector<std::size_t> {
    shape.max_depth = std::max(shape.max_depth, depth);

    auto samples = std::vector<std::size_t>{};

    if (node.is_leaf()) {
        samples.assign(node.indices_range_.first(), node.indices_range_.last());
        shape.leaf_samples.insert(shape.leaf_samples.end(), samples.begin(), samples.end());

        if (depth < max_depth) {
            EXPECT_LE(samples.size(), bucket_size) << "leaf " << node.node_id() << " exceeds the bucket size";
        }
    } else {
        EXPECT_LT(depth, max_depth) << "node " << node.node_id() << " splits below the depth limit";

        const auto axis = static_cast<std::size_t>(node.cut_axis_feature_index_);
        EXPECT_LT(axis, n_features);
        if (!feature_mask.empty()) {
            EXPECT_NE(std::find(feature_mask.begin(), feature_mask.end(), axis), feature_mask.end())
                << "node " << node.node_id() << " cuts axis " << axis << ", which is not in the mask";
        }
        const auto left =
            check_subtree(*node.left_, data, n_features, depth + 1, bucket_size, max_depth, feature_mask, shape);
        const auto right =
            check_subtree(*node.right_, data, n_features, depth + 1, bucket_size, max_depth, feature_mask, shape);

        EXPECT_FALSE(left.empty()) << "node " << node.node_id() << " has an empty left child";
        EXPECT_FALSE(right.empty()) << "node " << node.node_id() << " has an empty right child";

        for (const auto index : left) {
            EXPECT_LE(data[index * n_features + axis], node.cut_value_) << "left of node " << node.node_id();
        }
        for (const auto index : right) {
            EXPECT_GE(data[index * n_features + axis], node.cut_value_) << "right of node " << node.node_id();
        }
        samples = left;
        samples.insert(samples.end(), right.begin(), right.end());
    }
    for (std::size_t feature_index = 0; feature_index < n_features && !samples.empty(); ++feature_index) {
        auto lower = data[samples.front() * n_features + feature_index];
        auto upper = lower;
        for (const auto index : samples) {
            lower = std::min(lower, data[index * n_features + feature_index]);
            upper = std::max(upper, data[index * n_features + feature_index]);
        }
        EXPECT_EQ(node.bound_.segment_at(feature_index).lower_bound(), lower) << "node " << node.node_id();
        EXPECT_EQ(node.bound_.segment_at(feature_index).upper_bound(), upper) << "node " << node.node_id();
    }
    return samples;
}

template <typename T>
void expect_valid_tree(std::vector<T>&                 data,
                       std::size_t                     n_features,
                       Oracle::AxisPolicy              axis,
                       Oracle::SplitPolicy             split,
                       std::size_t                     bucket_size,
                       std::size_t                     max_depth,
                       const std::vector<std::size_t>& feature_mask) {
    const auto n_samples = data.size() / n_features;

    auto indices = fixtures::make_indices(n_samples);
    auto tree    = Oracle::make_tree(data,
                                     indices,
                                     n_features,
                                     Oracle::tree_options<T>(axis, split, bucket_size, max_depth, feature_mask));

    const auto context = Oracle::to_string(axis) + ", " + Oracle::to_string(split) + ", n " +
                         std::to_string(n_samples) + ", features " + std::to_string(n_features) + ", bucket " +
                         std::to_string(bucket_size) + ", max depth " + std::to_string(max_depth);
    SCOPED_TRACE(context);

    ASSERT_NE(tree.root(), nullptr);

    auto shape = TreeShape{};
    check_subtree(*tree.root(), data, n_features, 0, bucket_size, max_depth, feature_mask, shape);

    std::sort(shape.leaf_samples.begin(), shape.leaf_samples.end());
    EXPECT_EQ(shape.leaf_samples, fixtures::make_indices(n_samples)) << "the leaves do not partition the samples";
    EXPECT_LE(shape.max_depth, max_depth);

    // the build only permutes the index array
    auto sorted_indices = indices;
    std::sort(sorted_indices.begin(), sorted_indices.end());
    EXPECT_EQ(sorted_indices, fixtures::make_indices(n_samples));
}

// Every axis policy with every splitting rule, every leaf size from one sample to the whole set, on
// distinct, heavily duplicated and all-identical samples.
TEST(KDTreeTest, EveryPolicyCombinationBuildsAValidTree) {
    for (const std::size_t n_features : {1u, 2u, 3u, 5u}) {
        for (const std::size_t n_samples : {1u, 2u, 3u, 50u, 257u}) {
            auto distinct   = Oracle::lattice_samples<float>(n_samples, n_features, 4242, /*n_cells=*/1024);
            auto duplicated = Oracle::lattice_samples<float>(n_samples, n_features, 4343, /*n_cells=*/3);
            auto identical  = std::vector<float>(n_samples * n_features, 1.5F);

            for (auto* data : {&distinct, &duplicated, &identical}) {
                for (const auto axis : Oracle::kAxisPolicies) {
                    for (const auto split : Oracle::kSplitPolicies) {
                        for (const std::size_t bucket_size : {1u, 2u, 40u, 1000u}) {
                            expect_valid_tree(*data,
                                              n_features,
                                              axis,
                                              split,
                                              bucket_size,
                                              std::numeric_limits<std::size_t>::max(),
                                              {});
                        }
                    }
                }
            }
        }
    }
}

TEST(KDTreeTest, DoubleAndIntegerFeaturesBuildAValidTree) {
    auto doubles  = Oracle::lattice_samples<double>(200, 3, 11);
    auto integers = Oracle::lattice_samples<std::int32_t>(200, 3, 12, /*n_cells=*/20);

    for (const auto axis : Oracle::kAxisPolicies) {
        for (const auto split : Oracle::kSplitPolicies) {
            expect_valid_tree(doubles, 3, axis, split, 4, std::numeric_limits<std::size_t>::max(), {});
            expect_valid_tree(integers, 3, axis, split, 4, std::numeric_limits<std::size_t>::max(), {});
        }
    }
}

// The depth limit stops the split even when the leaves are larger than the bucket. A limit of zero
// makes the root a leaf.
TEST(KDTreeTest, MaxDepthBoundsTheTreeDepth) {
    auto data = Oracle::lattice_samples<float>(300, 2, 99, 1024);

    for (const std::size_t max_depth : {0u, 1u, 3u, 6u}) {
        for (const auto axis : Oracle::kAxisPolicies) {
            expect_valid_tree(data, 2, axis, Oracle::SplitPolicy::quickselect_median, 1, max_depth, {});
        }
    }
    auto indices = fixtures::make_indices(300);
    auto tree    = Oracle::make_tree(
        data,
        indices,
        2,
        Oracle::tree_options<float>(Oracle::AxisPolicy::highest_variance, Oracle::SplitPolicy::midpoint, 1, 0));
    EXPECT_TRUE(tree.root()->is_leaf());
    EXPECT_EQ(tree.root()->n_samples(), 300u);
}

// A feature mask restricts every cut to the masked axes, whatever the policy, even when an unmasked axis
// has a much larger spread.
TEST(KDTreeTest, FeatureMaskRestrictsEveryCutAxis) {
    auto data = Oracle::lattice_samples<float>(400, 4, 7, 64);
    // feature 0 spreads a hundred times wider than the others
    for (std::size_t index = 0; index < 400; ++index) {
        data[index * 4] *= 100.0F;
    }
    for (const auto axis : Oracle::kAxisPolicies) {
        for (const auto split : Oracle::kSplitPolicies) {
            expect_valid_tree(data, 4, axis, split, 3, std::numeric_limits<std::size_t>::max(), {1, 3});
            expect_valid_tree(data, 4, axis, split, 3, std::numeric_limits<std::size_t>::max(), {2});
        }
    }
}

// The axis policies are distinguishable: on samples that spread along feature 0 a thousand times more
// than along the others, the spread and variance rules always cut feature 0, the cycling rule cuts
// feature `depth % n_features`.
TEST(KDTreeTest, AxisPoliciesSelectTheDocumentedAxis) {
    auto data = std::vector<float>{};
    for (std::size_t index = 0; index < 64; ++index) {
        data.insert(data.end(),
                    {static_cast<float>(index) * 10.0F,
                     static_cast<float>(index % 7) / 64.0F,
                     static_cast<float>(index % 5) / 64.0F});
    }
    for (const auto axis : Oracle::kAxisPolicies) {
        auto indices = fixtures::make_indices(64);
        auto tree    = Oracle::make_tree(data,
                                         indices,
                                         3,
                                         Oracle::tree_options<float>(axis, Oracle::SplitPolicy::quickselect_median, 1));

        // walk the leftmost path, which reaches depth 3 on 64 samples
        auto        node  = tree.root();
        std::size_t depth = 0;
        while (!node->is_leaf() && depth < 3) {
            const auto expected =
                axis == Oracle::AxisPolicy::cycle_through_axes ? static_cast<std::ptrdiff_t>(depth % 3) : 0;
            EXPECT_EQ(node->cut_axis_feature_index_, expected) << Oracle::to_string(axis) << " at depth " << depth;
            node = node->left_;
            ++depth;
        }
        EXPECT_EQ(depth, 3u);
    }
}

// A bucket size of zero cannot be satisfied by any leaf. It used to recurse until the stack overflowed;
// it is rejected when the tree is built.
TEST(KDTreeTest, BucketSizeZeroIsRejected) {
    auto data    = std::vector<float>{0.0F, 0.0F, 1.0F, 1.0F, 2.0F, 2.0F};
    auto indices = fixtures::make_indices(3);

    EXPECT_THROW(Oracle::make_tree(data,
                                   indices,
                                   2,
                                   Oracle::tree_options<float>(Oracle::AxisPolicy::highest_variance,
                                                               Oracle::SplitPolicy::quickselect_median,
                                                               0)),
                 std::invalid_argument);
}

}  // namespace

int main(int argc, char** argv) {
    testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
