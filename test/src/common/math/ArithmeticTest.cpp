// The arithmetic helpers live in their own header now, so this test includes only that one: it also
// proves the header is self-contained.
#include <gtest/gtest.h>

#include "ffcl/common/math/Arithmetic.hpp"

#include <limits>
#include <stdexcept>
#include <vector>

TEST(ArithmeticTest, AbsKeepsTheArgumentType) {
    EXPECT_EQ(ffcl::common::abs(-1), 1);
    EXPECT_EQ(ffcl::common::abs(0), 0);
    EXPECT_EQ(ffcl::common::abs(1), 1);

    EXPECT_EQ(ffcl::common::abs(-1.5), 1.5);
    EXPECT_EQ(ffcl::common::abs(0.0), 0.0);
    EXPECT_EQ(ffcl::common::abs(1.5), 1.5);

    // std::abs promotes a short to int; the library's abs must not, or the value type of a bound changes.
    static_assert(std::is_same_v<decltype(ffcl::common::abs(static_cast<short>(-3))), short>);
    static_assert(std::is_same_v<decltype(ffcl::common::abs(static_cast<float>(-3))), float>);
}

TEST(ArithmeticTest, AbsRejectsNonArithmeticTypes) {
    const char* text = "test";
    EXPECT_THROW(ffcl::common::abs(text), std::invalid_argument);
}

TEST(ArithmeticTest, DivisionReturnsTheDefaultOnAZeroDenominator) {
    EXPECT_EQ(ffcl::common::division(10, 2), 5);
    EXPECT_EQ(ffcl::common::division(10, 3), 3);
    EXPECT_EQ(ffcl::common::division(10, 0), 0);
    EXPECT_EQ(ffcl::common::division(10, 0, -1), -1);

    EXPECT_EQ(ffcl::common::division(10.0, 2.0), 5.0);
    EXPECT_EQ(ffcl::common::division(10.0, 0.0), 0.0);
    EXPECT_EQ(ffcl::common::division(10.0, 0.0, 2.5), 2.5);
}

TEST(ArithmeticTest, CenterRoundsLeftForIntegralIntervals) {
    // [1, 4] splits at 2, so the upper half is [2, 4]
    EXPECT_EQ(ffcl::common::compute_center_with_left_rounding(1, 4), 2);
    EXPECT_EQ(ffcl::common::compute_size_from_center_with_left_rounding(1, 4), 3);

    // a negative interval rounds towards the lower bound as well
    EXPECT_EQ(ffcl::common::compute_center_with_left_rounding(-2, 0), -2);
    EXPECT_EQ(ffcl::common::compute_size_from_center_with_left_rounding(-2, 0), 3);

    EXPECT_EQ(ffcl::common::compute_center_with_left_rounding(-5, -1), -4);
    EXPECT_EQ(ffcl::common::compute_size_from_center_with_left_rounding(-5, -1), 4);
}

TEST(ArithmeticTest, CenterIsThePlainMidpointForFloatingPoint) {
    EXPECT_EQ(ffcl::common::compute_center_with_left_rounding(0.0, 4.0), 2.0);
    EXPECT_EQ(ffcl::common::compute_size_from_center_with_left_rounding(0.0, 4.0), 2.0);

    EXPECT_EQ(ffcl::common::compute_center_with_left_rounding(-3.0f, 1.0f), -1.0f);
    EXPECT_EQ(ffcl::common::compute_size_from_center_with_left_rounding(-3.0f, 1.0f), 2.0f);
}

TEST(ArithmeticTest, ToTypeCopiesWhenTheTypeAlreadyMatches) {
    const auto values = std::vector<int>{1, 2, 3};

    const auto same = ffcl::common::to_type<int>(values.begin(), values.end());
    EXPECT_EQ(same, values);
}

TEST(ArithmeticTest, ToTypeConvertsElementWise) {
    const auto integers = std::vector<int>{1, 2, 3};
    const auto doubles  = ffcl::common::to_type<double>(integers.begin(), integers.end());
    EXPECT_EQ(doubles, (std::vector<double>{1.0, 2.0, 3.0}));

    // the conversion truncates towards zero, as static_cast does
    const auto floats = std::vector<double>{1.9, -2.9, 3.1};
    const auto ints   = ffcl::common::to_type<int>(floats.begin(), floats.end());
    EXPECT_EQ(ints, (std::vector<int>{1, -2, 3}));
}
