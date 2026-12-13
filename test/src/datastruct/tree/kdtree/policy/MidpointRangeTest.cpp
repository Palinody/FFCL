#include <gtest/gtest.h>

#include "ffcl/common/Views.hpp"
#include "ffcl/datastruct/tree/kdtree/policy/SplittingRulePolicy.hpp"

#include "base_fixtures/ClusteringFixtures.hpp"

#include <cstddef>
#include <span>
#include <vector>

namespace {

using IndicesType  = std::span<std::size_t>;
using SamplesType  = ffcl::SamplesView<float>;
using MidpointRule = ffcl::datastruct::kdtree::policy::MidpointRange<IndicesType, SamplesType>;

// The pivot is the largest value on the left side and every value on the right is strictly greater, so the query
// routing (`query < pivot ? left : right`) and the node boxes stay valid.
TEST(MidpointRangeTest, PivotIsTheLargestValueOnTheLeftAndTheRightIsStrictlyGreater) {
    auto&      data    = ffcl::fixtures::two_blobs();
    const auto samples = ffcl::make_samples_view(data, 2);
    auto       indices = ffcl::fixtures::make_indices(data.size() / 2);

    const auto split = MidpointRule{}(IndicesType(indices), samples, /*feature_index=*/0);

    ASSERT_FALSE(split.left.empty()) << "the left side must not be empty";
    ASSERT_FALSE(split.right.empty()) << "the right side must not be empty";
    EXPECT_EQ(split.pivot.data(), split.left.data() + split.left.size() - 1)
        << "the pivot is the last element on the left";
    EXPECT_EQ(split.pivot.data() + 1, split.right.data());
    EXPECT_EQ(split.pivot[0], indices[split.pivot_position]);

    const auto pivot_value = ffcl::element(samples, static_cast<std::size_t>(split.pivot[0]), std::size_t{0});
    for (const auto index : split.left) {
        EXPECT_LE(ffcl::element(samples, static_cast<std::size_t>(index), std::size_t{0}), pivot_value);
    }
    for (const auto index : split.right) {
        EXPECT_GT(ffcl::element(samples, static_cast<std::size_t>(index), std::size_t{0}), pivot_value);
    }
}

TEST(MidpointRangeTest, TheRangesPartitionTheInput) {
    auto& data    = ffcl::fixtures::two_blobs();
    auto  indices = ffcl::fixtures::make_indices(data.size() / 2);

    const auto split = MidpointRule{}(IndicesType(indices), ffcl::make_samples_view(data, 2), /*feature_index=*/0);

    EXPECT_EQ(split.left.size() + split.right.size(), indices.size());
    EXPECT_EQ(split.left.data() + split.left.size(), split.right.data());
}

// When the axis has no extent the midpoint cannot split, and the rule falls back to the median.
TEST(MidpointRangeTest, FallsBackToTheMedianWhenTheAxisHasNoExtent) {
    auto data    = std::vector<float>{0.0F, 0.0F, 0.0F, 1.0F, 0.0F, 2.0F, 0.0F, 3.0F};
    auto indices = ffcl::fixtures::make_indices(data.size() / 2);

    const auto split = MidpointRule{}(IndicesType(indices), ffcl::make_samples_view(data, 2), /*feature_index=*/0);

    EXPECT_FALSE(split.left.empty());
    EXPECT_FALSE(split.right.empty());
    EXPECT_EQ(split.left.size() + split.right.size(), indices.size());
}

}  // namespace

int main(int argc, char** argv) {
    testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
