#include "ffcl/datastruct/tree/kdtree/policy/SplittingRulePolicy.hpp"
#include "ffcl/common/Views.hpp"

#include "Range2DBaseFixture.hpp"

#include "gtest/gtest.h"

#include <memory>
#include <span>
#include <vector>

template <typename SampleType>
class SplittingRulePolicyTestFixture : public Range2DBaseFixture<SampleType> {};

using DataTypes = ::testing::Types<int, float, double>;
TYPED_TEST_SUITE(SplittingRulePolicyTestFixture, DataTypes);

// Both rules, called through the policy base the tree holds, split every node size into a non-empty left side
// that ends with the pivot and a right side, together covering the node.
TYPED_TEST(SplittingRulePolicyTestFixture, BothRulesSplitThroughTheBase) {
    using SampleType  = TypeParam;
    using IndicesType = std::span<std::size_t>;
    using SamplesType = ffcl::SamplesView<const SampleType, ffcl::dynamic_extent, 2>;
    using PolicyType  = ffcl::datastruct::kdtree::policy::SplittingRulePolicy<IndicesType, SamplesType>;

    const auto rules = std::vector<std::shared_ptr<PolicyType>>{
        std::make_shared<ffcl::datastruct::kdtree::policy::QuickselectMedianRange<IndicesType, SamplesType>>(),
        std::make_shared<ffcl::datastruct::kdtree::policy::MidpointRange<IndicesType, SamplesType>>()};

    for (std::size_t n_samples = 1; n_samples <= 12; ++n_samples) {
        const auto data    = this->generate_random_uniform_vector(n_samples, 2, SampleType{-5}, SampleType{5});
        const auto samples = ffcl::make_samples_view<2>(data);

        for (const auto& rule : rules) {
            auto indices = this->generate_indices(n_samples);

            const auto split = (*rule)(IndicesType(indices), samples, 1);

            ASSERT_FALSE(split.left.empty());
            ASSERT_EQ(split.left.back(), split.pivot[0]);
            ASSERT_EQ(split.left.size() + split.right.size(), n_samples);
        }
    }
}

int main(int argc, char** argv) {
    testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
