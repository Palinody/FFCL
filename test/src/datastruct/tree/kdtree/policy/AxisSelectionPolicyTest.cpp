
#include "ffcl/datastruct/tree/kdtree/policy/AxisSelectionPolicy.hpp"
#include "ffcl/common/Views.hpp"
#include "ffcl/datastruct/bounds/Box.hpp"

#include "gtest/gtest.h"

#include <algorithm>
#include <span>
#include <vector>

namespace {

using TestSegmentType = ffcl::datastruct::bounds::Segment<float>;
using TestBoundType   = ffcl::datastruct::bounds::Box<float>;
using IndicesType     = std::span<std::size_t>;
using SamplesType     = ffcl::SamplesView<float>;

auto mask_of(std::initializer_list<std::size_t> features) -> std::vector<std::size_t> {
    return std::vector<std::size_t>(features);
}

// A box of three features with the given extents.
auto make_bound(float first_extent, float second_extent, float third_extent) -> TestBoundType {
    return TestBoundType{TestSegmentType{0.0F, first_extent},
                         TestSegmentType{0.0F, second_extent},
                         TestSegmentType{0.0F, third_extent}};
}

}  // namespace

// Without a mask the longest axis is the one with the largest extent.
TEST(AxisSelectionPolicyTest, LongestAxisWithoutMask) {
    const auto bound = make_bound(1.0F, 3.0F, 2.0F);

    EXPECT_EQ(ffcl::datastruct::kdtree::algorithms::select_longest_axis(bound), 1u);
}

// With a mask only the masked features are candidates.
TEST(AxisSelectionPolicyTest, LongestAxisUnderMask) {
    const auto bound = make_bound(1.0F, 3.0F, 2.0F);

    EXPECT_EQ(ffcl::datastruct::kdtree::algorithms::select_longest_axis(bound, mask_of({0, 2})), 2u);
    EXPECT_EQ(ffcl::datastruct::kdtree::algorithms::select_longest_axis(bound, mask_of({0})), 0u);
}

// A box with no extent at all has to return a feature the mask allows, not feature 0. It used to fall
// back to feature 0 even when the mask excluded it.
TEST(AxisSelectionPolicyTest, LongestAxisOfAFlatBoxStaysInsideTheMask) {
    const auto bound = make_bound(0.0F, 0.0F, 0.0F);

    const auto feature_index = ffcl::datastruct::kdtree::algorithms::select_longest_axis(bound, mask_of({1, 2}));

    EXPECT_TRUE(feature_index == 1u || feature_index == 2u) << "feature " << feature_index << " is outside the mask";
}

// The policy forwards its mask to the algorithm and keeps the setters it inherits from the shared base.
TEST(AxisSelectionPolicyTest, MaximumSpreadHonoursTheMask) {
    using PolicyType = ffcl::datastruct::kdtree::policy::MaximumSpreadBuild<IndicesType, SamplesType, TestBoundType>;

    auto policy = PolicyType{};
    policy.feature_mask(std::vector<std::size_t>{2});

    const auto bound = make_bound(9.0F, 5.0F, 1.0F);

    auto indices = std::vector<std::size_t>{0, 1};
    auto samples = std::vector<float>{0.0F, 0.0F, 0.0F, 1.0F, 1.0F, 1.0F};

    EXPECT_EQ(policy(IndicesType(indices), ffcl::make_samples_view(samples, 3), 0, bound), 2u);
    EXPECT_TRUE(std::ranges::equal(policy.feature_mask(), std::vector<std::size_t>{2}));
}

// A node holding a single sample has no variance and no spread, so the axis is drawn at random. It has to
// be drawn among the masked features only; it used to be drawn among all of them.
TEST(AxisSelectionPolicyTest, SingleSampleAxisIsDrawnFromTheMask) {
    auto indices = std::vector<std::size_t>{0};
    auto samples = std::vector<float>{0.0F, 0.0F, 0.0F};

    const auto mask = std::vector<std::size_t>{2};

    for (int repetition = 0; repetition < 200; ++repetition) {
        const auto feature_index =
            ffcl::datastruct::kdtree::algorithms::select_largest_variance_axis(std::span<const std::size_t>(indices),
                                                                               ffcl::make_samples_view(samples, 3),
                                                                               0.1,
                                                                               mask);

        EXPECT_EQ(feature_index, 2u) << "the only masked feature has to be chosen";
    }
}

// The cycling policy walks the mask in order and wraps around.
TEST(AxisSelectionPolicyTest, CycleThroughAxesFollowsTheMask) {
    using PolicyType = ffcl::datastruct::kdtree::policy::CycleThroughAxesBuild<IndicesType, SamplesType, TestBoundType>;

    auto policy = PolicyType{};
    policy.feature_mask(std::vector<std::size_t>{1, 2});

    auto       indices = std::vector<std::size_t>{0};
    auto       samples = std::vector<float>{0.0F, 0.0F, 0.0F};
    const auto bound   = make_bound(1.0F, 1.0F, 1.0F);

    EXPECT_EQ(policy(IndicesType(indices), ffcl::make_samples_view(samples, 3), 0, bound), 1u);
    EXPECT_EQ(policy(IndicesType(indices), ffcl::make_samples_view(samples, 3), 1, bound), 2u);
    EXPECT_EQ(policy(IndicesType(indices), ffcl::make_samples_view(samples, 3), 2, bound), 1u);

    // without a mask it cycles through every feature
    auto unmasked = PolicyType{};
    EXPECT_EQ(unmasked(IndicesType(indices), ffcl::make_samples_view(samples, 3), 1, bound), 1u);
    EXPECT_EQ(unmasked(IndicesType(indices), ffcl::make_samples_view(samples, 3), 4, bound), 1u);
}

// The highest-variance policy picks the widest feature of the mask, and the mask setters are the ones the
// shared base provides.
TEST(AxisSelectionPolicyTest, HighestVarianceHonoursTheMask) {
    using PolicyType = ffcl::datastruct::kdtree::policy::HighestVarianceBuild<IndicesType, SamplesType, TestBoundType>;

    // four samples, feature 0 constant, feature 1 and 2 spread; feature 2 spreads most
    auto samples = std::vector<float>{0.0F, 0.0F, 0.0F, 1.0F, 1.0F, 10.0F, 2.0F, 2.0F, 20.0F, 3.0F, 3.0F, 30.0F};
    auto indices = std::vector<std::size_t>{0, 1, 2, 3};

    const auto bound = make_bound(3.0F, 3.0F, 30.0F);

    auto policy = PolicyType{};
    policy.sampling_rate(1.0);
    policy.feature_mask(std::vector<std::size_t>{0, 1});

    const auto feature_index = policy(IndicesType(indices), ffcl::make_samples_view(samples, 3), 0, bound);

    EXPECT_TRUE(feature_index == 0u || feature_index == 1u) << "feature " << feature_index << " is outside the mask";
    EXPECT_TRUE(std::ranges::equal(policy.feature_mask(), std::vector<std::size_t>{0, 1}));
}

int main(int argc, char** argv) {
    testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}