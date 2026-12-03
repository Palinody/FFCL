#include <gtest/gtest.h>

#include "ffcl/common/math/Arithmetic.hpp"

#include <cstddef>
#include <limits>
#include <vector>

TEST(ArithmeticTest, AbsKeepsTheArgumentType) {
    EXPECT_EQ(ffcl::common::abs(-1), 1);
    EXPECT_EQ(ffcl::common::abs(0), 0);
    EXPECT_EQ(ffcl::common::abs(1), 1);

    EXPECT_EQ(ffcl::common::abs(-1.0), 1.0);
    EXPECT_EQ(ffcl::common::abs(0.0), 0.0);
    EXPECT_EQ(ffcl::common::abs(1.0), 1.0);

    // a small integral type stays small instead of being promoted to int
    static_assert(std::is_same_v<decltype(ffcl::common::abs(std::int8_t{-3})), std::int8_t>);
    static_assert(std::is_same_v<decltype(ffcl::common::abs(-3.0F)), float>);
}

TEST(ArithmeticTest, DivisionReturnsTheDefaultOnAZeroDenominator) {
    EXPECT_EQ(ffcl::common::division(10, 2), 5);
    EXPECT_EQ(ffcl::common::division(10, 3), 3);
    EXPECT_EQ(ffcl::common::division(10, 0), 0);
    EXPECT_EQ(ffcl::common::division(10, 0, -1), -1);

    EXPECT_NEAR(ffcl::common::division(10.0, 2.0), 5.0, std::numeric_limits<double>::epsilon());
    EXPECT_NEAR(ffcl::common::division(10.0, 3.0), 3.3333333333333333, 1e-14);
    EXPECT_EQ(ffcl::common::division(10.0, 0.0), 0.0);
}

TEST(ArithmeticTest, ToTypeConvertsEveryElement) {
    const auto integers = std::vector<int>{1, 2, 3};

    const auto as_doubles = ffcl::common::to_type<double>(integers.begin(), integers.end());
    ASSERT_EQ(as_doubles.size(), 3u);
    EXPECT_EQ(as_doubles[0], 1.0);
    EXPECT_EQ(as_doubles[1], 2.0);
    EXPECT_EQ(as_doubles[2], 3.0);

    // a conversion to the same type is a plain copy
    const auto as_integers = ffcl::common::to_type<int>(integers.begin(), integers.end());
    EXPECT_EQ(as_integers, integers);

    const auto reals    = std::vector<double>{1.2, -2.3, 3.99999};
    const auto truncated = ffcl::common::to_type<int>(reals.begin(), reals.end());
    ASSERT_EQ(truncated.size(), 3u);
    EXPECT_EQ(truncated[0], 1);
    EXPECT_EQ(truncated[1], -2);
    EXPECT_EQ(truncated[2], 3);
}

TEST(ArithmeticTest, CenterRoundsTowardsTheLowerBoundForIntegralRanges) {
    EXPECT_EQ(ffcl::common::compute_center_with_left_rounding(-2, 0), -2);
    EXPECT_EQ(ffcl::common::compute_center_with_left_rounding(0, 4), 2);
    EXPECT_EQ(ffcl::common::compute_center_with_left_rounding(0, 3), 1);
    EXPECT_EQ(ffcl::common::compute_center_with_left_rounding(1, 2), 1);
}

TEST(ArithmeticTest, CenterIsThePlainMidpointForFloatingPointRanges) {
    EXPECT_EQ(ffcl::common::compute_center_with_left_rounding(0.0, 4.0), 2.0);
    EXPECT_EQ(ffcl::common::compute_center_with_left_rounding(-1.0, 1.0), 0.0);
}

TEST(ArithmeticTest, SizeFromCenterCountsTheUpperHalfInclusively) {
    EXPECT_EQ(ffcl::common::compute_size_from_center_with_left_rounding(0, 3), 3);
    EXPECT_EQ(ffcl::common::compute_size_from_center_with_left_rounding(0, 4), 3);
    EXPECT_EQ(ffcl::common::compute_size_from_center_with_left_rounding(0.0, 4.0), 2.0);
}
