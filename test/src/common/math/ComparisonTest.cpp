#include <gtest/gtest.h>

#include "ffcl/common/math/Comparison.hpp"

#include <cstddef>
#include <limits>
#include <utility>
#include <vector>

TEST(ComparisonTest, EqualityIsExactForIntegralValues) {
    EXPECT_TRUE(ffcl::common::equality(1, 1));
    EXPECT_TRUE(ffcl::common::equality(-1, -1));
    EXPECT_FALSE(ffcl::common::equality(1, -1));
}

TEST(ComparisonTest, EqualityToleratesOneEpsilon) {
    EXPECT_TRUE(ffcl::common::equality(1.0, 1.0));
    EXPECT_TRUE(ffcl::common::equality(-1.0, -1.0));
    EXPECT_TRUE(ffcl::common::equality(1.0, 1.0 + std::numeric_limits<double>::epsilon()));
    EXPECT_TRUE(ffcl::common::equality(1.0, 1.0 - std::numeric_limits<double>::epsilon()));

    // two epsilons are already too much
    EXPECT_FALSE(ffcl::common::equality(
        1.0, 1.0 + std::numeric_limits<double>::epsilon() + std::numeric_limits<double>::epsilon()));
    EXPECT_FALSE(ffcl::common::equality(
        1.0, 1.0 - std::numeric_limits<double>::epsilon() - std::numeric_limits<double>::epsilon()));

    EXPECT_TRUE(ffcl::common::equality(1.0F, 1.0F + std::numeric_limits<float>::epsilon()));
    EXPECT_FALSE(ffcl::common::equality(
        1.0F, 1.0F + std::numeric_limits<float>::epsilon() + std::numeric_limits<float>::epsilon()));

    EXPECT_FALSE(ffcl::common::equality(std::numeric_limits<float>::min(), std::numeric_limits<float>::max()));
}

TEST(ComparisonTest, InequalityIsTheNegationOfEquality) {
    EXPECT_FALSE(ffcl::common::inequality(1, 1));
    EXPECT_TRUE(ffcl::common::inequality(1, -1));
    EXPECT_FALSE(ffcl::common::inequality(1.0, 1.0 + std::numeric_limits<double>::epsilon()));
    EXPECT_TRUE(ffcl::common::inequality(1.0, 1.0 + 2 * std::numeric_limits<double>::epsilon()));
}

TEST(ComparisonTest, AreContainersEqualComparesWholeRanges) {
    const auto left  = std::vector<int>{1, 2, 3, 4, 5};
    const auto equal = std::vector<int>{1, 2, 3, 4, 5};
    const auto other = std::vector<int>{1, 2, 3, 4, 6};

    EXPECT_TRUE(ffcl::common::are_containers_equal(left, equal));
    EXPECT_FALSE(ffcl::common::are_containers_equal(left, other));

    // a prefix of the right range is enough for the iterator form
    EXPECT_TRUE(ffcl::common::are_containers_equal(left.begin(), left.end(), equal.begin()));
    EXPECT_FALSE(ffcl::common::are_containers_equal(left.begin(), left.end(), other.begin()));
}

TEST(ComparisonTest, AreContainersEqualTakesAToleranceForFloatingPointValues) {
    const auto left  = std::vector<float>{1.0F, 2.0F, 3.0F, 4.0F, 5.0F};
    const auto close = std::vector<float>{1.0F, 2.0F, 3.0F, 4.0F, 5.000001F};
    const auto far   = std::vector<float>{1.0F, 2.0F, 3.0F, 4.0F, 6.0F};

    EXPECT_TRUE(ffcl::common::are_containers_equal(left, close, 0.00001F));
    EXPECT_FALSE(ffcl::common::are_containers_equal(left, far, 0.00001F));
    EXPECT_TRUE(ffcl::common::are_containers_equal(left.begin(), left.end(), close.begin(), 0.00001F));
    EXPECT_FALSE(ffcl::common::are_containers_equal(left.begin(), left.end(), far.begin(), 0.00001F));
}

TEST(ComparisonTest, AreContainersEqualRejectsDifferentLengths) {
    const auto shorter = std::vector<int>{1, 2, 3};
    const auto longer  = std::vector<int>{1, 2, 3, 4};

    EXPECT_FALSE(ffcl::common::are_containers_equal(shorter, longer));
}

TEST(ComparisonTest, CountMatchesCountsEqualPositions) {
    const auto left  = std::vector<int>{1, 2, 3, 4, -5};
    const auto right = std::vector<int>{1, 2, 6, 7, -5};

    EXPECT_EQ(ffcl::common::count_matches(left.begin(), left.end(), right.begin()), 3u);
}

TEST(ComparisonTest, CountMatchesForValueOnlyCountsThatValue) {
    const auto left  = std::vector<int>{1, 4, 3, 4, 5};
    const auto right = std::vector<int>{2, 4, 6, 4, 10};

    EXPECT_EQ(ffcl::common::count_matches_for_value(left.begin(), left.end(), right.begin(), 4), 2u);
}

TEST(ComparisonTest, IsElementInFindsTheElement) {
    const auto data = std::vector<int>{1, 2, 3, 4, 5, 6};

    EXPECT_TRUE(ffcl::common::is_element_in(data.begin(), data.end(), 4));
    EXPECT_FALSE(ffcl::common::is_element_in(data.begin(), data.end(), 7));
}

TEST(ComparisonTest, IsElementNotInIsTheNegation) {
    const auto data = std::vector<int>{1, 2, 3, 4, 5, 6};

    EXPECT_FALSE(ffcl::common::is_element_not_in(data.begin(), data.end(), 4));
    EXPECT_TRUE(ffcl::common::is_element_not_in(data.begin(), data.end(), 7));
}

TEST(ComparisonTest, IsElementInFirstComparesTheFirstMemberOfPairs) {
    const auto data = std::vector<std::pair<float, int>>{{1.1F, 1}, {2.2F, 2}, {3.3F, 3}};

    EXPECT_TRUE(ffcl::common::is_element_in_first(data.begin(), data.end(), 2.2F));
    EXPECT_FALSE(ffcl::common::is_element_in_first(data.begin(), data.end(), 4.4F));
}

TEST(ComparisonTest, IsElementNotInFirstIsTheNegation) {
    const auto data = std::vector<std::pair<int, float>>{{1, 1.1F}, {2, 2.2F}, {3, 3.3F}};

    EXPECT_FALSE(ffcl::common::is_element_not_in_first(data.begin(), data.end(), 2));
    EXPECT_TRUE(ffcl::common::is_element_not_in_first(data.begin(), data.end(), 4));
}
