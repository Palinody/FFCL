
#include "ffcl/common/Utils.hpp"

#include "Range2DBaseFixture.hpp"

#include "gtest/gtest.h"

#include "ffcl/datastruct/tree/kdtree/policy/AxisSelectionPolicy.hpp"

template <typename DataType>
class AxisSelectionPolicyTestFixture : public Range2DBaseFixture<DataType> {
  public:
    void SetUp() override {
        if constexpr (std::is_integral_v<DataType> && std::is_signed_v<DataType>) {
            lower_bound_ = -1;
            upper_bound_ = 1;

        } else if constexpr (std::is_integral_v<DataType> && std::is_unsigned_v<DataType>) {
            lower_bound_ = 0;
            upper_bound_ = 1;

        } else if constexpr (std::is_floating_point_v<DataType>) {
            lower_bound_ = -1;
            upper_bound_ = 1;
        }
        min_n_samples_  = 1;
        max_n_samples_  = 10;
        n_features_     = 1;
        n_random_tests_ = 5;
    }

  protected:
    DataType    lower_bound_;
    DataType    upper_bound_;
    std::size_t min_n_samples_;
    std::size_t max_n_samples_;
    std::size_t n_features_;
    std::size_t n_random_tests_;
};

using DataTypes = ::testing::Types<int, std::size_t, float, double>;
TYPED_TEST_SUITE(AxisSelectionPolicyTestFixture, DataTypes, );

namespace {

using TestSegmentType = ffcl::datastruct::bounds::segment::LowerBoundAndUpperBound<float>;
using TestBoundType   = ffcl::datastruct::bounds::AABBWithCentroid<TestSegmentType>;

// A box of three features with the given extents.
auto make_bound(float first_extent, float second_extent, float third_extent) -> TestBoundType {
    return TestBoundType{std::vector<TestSegmentType>{TestSegmentType{0.0F, first_extent},
                                                      TestSegmentType{0.0F, second_extent},
                                                      TestSegmentType{0.0F, third_extent}}};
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

    EXPECT_EQ(ffcl::datastruct::kdtree::algorithms::select_longest_axis(bound, {0, 2}), 2u);
    EXPECT_EQ(ffcl::datastruct::kdtree::algorithms::select_longest_axis(bound, {0}), 0u);
}

// A box with no extent at all has to return a feature the mask allows, not feature 0. It used to fall
// back to feature 0 even when the mask excluded it.
TEST(AxisSelectionPolicyTest, LongestAxisOfAFlatBoxStaysInsideTheMask) {
    const auto bound = make_bound(0.0F, 0.0F, 0.0F);

    const auto feature_index = ffcl::datastruct::kdtree::algorithms::select_longest_axis(bound, {1, 2});

    EXPECT_TRUE(feature_index == 1u || feature_index == 2u) << "feature " << feature_index << " is outside the mask";
}

// The policy forwards its mask to the algorithm and keeps the setters it inherits from the shared base.
TEST(AxisSelectionPolicyTest, MaximumSpreadHonoursTheMask) {
    using PolicyType = ffcl::datastruct::kdtree::policy::
        MaximumSpreadBuild<std::vector<std::size_t>::iterator, std::vector<float>::iterator, TestBoundType>;

    auto policy = PolicyType{};
    policy.feature_mask(std::vector<std::size_t>{2});

    const auto bound = make_bound(9.0F, 5.0F, 1.0F);

    auto indices = std::vector<std::size_t>{0, 1};
    auto samples = std::vector<float>{0.0F, 0.0F, 0.0F, 1.0F, 1.0F, 1.0F};

    EXPECT_EQ(policy(indices.begin(), indices.end(), samples.begin(), samples.end(), 3, 0, bound), 2u);
    EXPECT_EQ(policy.feature_mask(), (std::vector<std::size_t>{2}));
}

// A node holding a single sample has no variance and no spread, so the axis is drawn at random. It has to
// be drawn among the masked features only; it used to be drawn among all of them.
TEST(AxisSelectionPolicyTest, SingleSampleAxisIsDrawnFromTheMask) {
    auto indices = std::vector<std::size_t>{0};
    auto samples = std::vector<float>{0.0F, 0.0F, 0.0F, 0.0F};

    const auto mask = std::vector<std::size_t>{2};

    for (int repetition = 0; repetition < 200; ++repetition) {
        const auto feature_index =
            ffcl::datastruct::kdtree::algorithms::select_largest_variance_axis<std::vector<std::size_t>::iterator,
                                                                               std::vector<float>::iterator,
                                                                               TestBoundType>(indices.begin(),
                                                                                              indices.end(),
                                                                                              samples.begin(),
                                                                                              samples.end(),
                                                                                              /*n_features=*/3,
                                                                                              0.1,
                                                                                              mask);

        EXPECT_EQ(feature_index, 2u) << "the only masked feature has to be chosen";
    }
}

// The cycling policy walks the mask in order and wraps around.
TEST(AxisSelectionPolicyTest, CycleThroughAxesFollowsTheMask) {
    using PolicyType = ffcl::datastruct::kdtree::policy::
        CycleThroughAxesBuild<std::vector<std::size_t>::iterator, std::vector<float>::iterator, TestBoundType>;

    auto policy = PolicyType{};
    policy.feature_mask(std::vector<std::size_t>{1, 2});

    auto       indices = std::vector<std::size_t>{0};
    auto       samples = std::vector<float>{0.0F, 0.0F, 0.0F};
    const auto bound   = make_bound(1.0F, 1.0F, 1.0F);

    EXPECT_EQ(policy(indices.begin(), indices.end(), samples.begin(), samples.end(), 3, 0, bound), 1u);
    EXPECT_EQ(policy(indices.begin(), indices.end(), samples.begin(), samples.end(), 3, 1, bound), 2u);
    EXPECT_EQ(policy(indices.begin(), indices.end(), samples.begin(), samples.end(), 3, 2, bound), 1u);

    // without a mask it cycles through every feature
    auto unmasked = PolicyType{};
    EXPECT_EQ(unmasked(indices.begin(), indices.end(), samples.begin(), samples.end(), 3, 1, bound), 1u);
    EXPECT_EQ(unmasked(indices.begin(), indices.end(), samples.begin(), samples.end(), 3, 4, bound), 1u);
}

// The highest-variance policy picks the widest feature of the mask, and the mask setters are the ones the
// shared base provides.
TEST(AxisSelectionPolicyTest, HighestVarianceHonoursTheMask) {
    using PolicyType = ffcl::datastruct::kdtree::policy::
        HighestVarianceBuild<std::vector<std::size_t>::iterator, std::vector<float>::iterator, TestBoundType>;

    // four samples, feature 0 constant, feature 1 and 2 spread; feature 2 spreads most
    auto samples = std::vector<float>{0.0F, 0.0F, 0.0F, 1.0F, 1.0F, 10.0F, 2.0F, 2.0F, 20.0F, 3.0F, 3.0F, 30.0F};
    auto indices = std::vector<std::size_t>{0, 1, 2, 3};

    const auto bound = make_bound(3.0F, 3.0F, 30.0F);

    auto policy = PolicyType{};
    policy.sampling_rate(1.0);
    policy.feature_mask(std::vector<std::size_t>{0, 1});

    const auto feature_index = policy(indices.begin(), indices.end(), samples.begin(), samples.end(), 3, 0, bound);

    EXPECT_TRUE(feature_index == 0u || feature_index == 1u) << "feature " << feature_index << " is outside the mask";
    EXPECT_EQ(policy.feature_mask(), (std::vector<std::size_t>{0, 1}));
}

int main(int argc, char** argv) {
    testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}