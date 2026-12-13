// The tolerant comparisons live in their own header now, so this test includes only that one: it also
// proves the header is self-contained.
#include <gtest/gtest.h>

#include "ffcl/common/math/Comparison.hpp"

#include <limits>
#include <utility>
#include <vector>

TEST(ComparisonTest, EqualityIsExactForIntegralValues) {
    EXPECT_TRUE(ffcl::common::equality(1, 1));
    EXPECT_TRUE(ffcl::common::equality(-1, -1));
    EXPECT_FALSE(ffcl::common::equality(1, -1));
}

TEST(ComparisonTest, EqualityToleratesOneEpsilonForFloatingPoint) {
    const auto epsilon = std::numeric_limits<double>::epsilon();

    EXPECT_TRUE(ffcl::common::equality(1.0, 1.0 + epsilon));
    EXPECT_TRUE(ffcl::common::equality(1.0, 1.0 - epsilon));
    // two epsilons are already too much slippage
    EXPECT_FALSE(ffcl::common::equality(1.0, 1.0 + 2 * epsilon));
}

TEST(ComparisonTest, InequalityIsTheNegationOfEquality) {
    EXPECT_FALSE(ffcl::common::inequality(1, 1));
    EXPECT_TRUE(ffcl::common::inequality(1, 2));

    const auto epsilon = std::numeric_limits<float>::epsilon();
    EXPECT_FALSE(ffcl::common::inequality(1.0f, 1.0f + epsilon));
    EXPECT_TRUE(ffcl::common::inequality(1.0f, 1.0f + 2 * epsilon));
}

TEST(ComparisonTest, AreContainersEqualIteratorForm) {
    const auto left  = std::vector<int>{1, 2, 3};
    const auto right = std::vector<int>{1, 2, 4};

    EXPECT_TRUE(ffcl::common::are_containers_equal(left.begin(), left.end(), left.begin()));
    EXPECT_FALSE(ffcl::common::are_containers_equal(left.begin(), left.end(), right.begin()));

    const auto close = std::vector<float>{1.0f, 2.0f, 3.0f};
    const auto off   = std::vector<float>{1.0f, 2.0f, 3.5f};

    EXPECT_TRUE(ffcl::common::are_containers_equal(close.begin(), close.end(), close.begin()));
    EXPECT_TRUE(ffcl::common::are_containers_equal(close.begin(), close.end(), off.begin(), 0.6f));
    EXPECT_FALSE(ffcl::common::are_containers_equal(close.begin(), close.end(), off.begin(), 0.4f));
}

TEST(ComparisonTest, AreContainersEqualRangeFormChecksTheSize) {
    const auto left        = std::vector<int>{1, 2, 3};
    const auto right       = std::vector<int>{1, 2, 4};
    const auto short_range = std::vector<int>{1, 2};

    EXPECT_TRUE(ffcl::common::are_containers_equal(left, left));
    EXPECT_FALSE(ffcl::common::are_containers_equal(left, right));
    // the iterator form would stop at the shorter range, the range form has to reject it
    EXPECT_FALSE(ffcl::common::are_containers_equal(left, short_range));
}

TEST(ComparisonTest, CountMatches) {
    const auto left  = std::vector<int>{1, 2, 3, 4, -5};
    const auto right = std::vector<int>{1, 2, 6, 7, -5};

    EXPECT_EQ(ffcl::common::count_matches(left.begin(), left.end(), right.begin()), 3u);
}

TEST(ComparisonTest, CountMatchesForValue) {
    const auto left  = std::vector<int>{1, 4, 3, 4, 5};
    const auto right = std::vector<int>{2, 4, 6, 4, 10};

    // only the two positions where both sides hold 4 count
    EXPECT_EQ(ffcl::common::count_matches_for_value(left.begin(), left.end(), right.begin(), 4), 2u);
}

TEST(ComparisonTest, IsElementInAndNotIn) {
    const auto data = std::vector<int>{1, 2, 3, 4, 5, 6};

    EXPECT_TRUE(ffcl::common::is_element_in(data.begin(), data.end(), 4));
    EXPECT_FALSE(ffcl::common::is_element_in(data.begin(), data.end(), 7));

    EXPECT_FALSE(ffcl::common::is_element_not_in(data.begin(), data.end(), 4));
    EXPECT_TRUE(ffcl::common::is_element_not_in(data.begin(), data.end(), 7));
}

TEST(ComparisonTest, IsElementInFirstComparesTheFirstMember) {
    const auto pairs = std::vector<std::pair<float, int>>{{1.1f, 1}, {2.2f, 2}, {3.3f, 3}};

    EXPECT_TRUE(ffcl::common::is_element_in_first(pairs.begin(), pairs.end(), 2.2f));
    EXPECT_FALSE(ffcl::common::is_element_in_first(pairs.begin(), pairs.end(), 4.4f));
}

TEST(ComparisonTest, IsElementNotInFirstIsTheNegation) {
    const auto pairs = std::vector<std::pair<int, float>>{{1, 1.1f}, {2, 2.2f}, {3, 3.3f}};

    EXPECT_FALSE(ffcl::common::is_element_not_in_first(pairs.begin(), pairs.end(), 2));
    EXPECT_TRUE(ffcl::common::is_element_not_in_first(pairs.begin(), pairs.end(), 4));
}
