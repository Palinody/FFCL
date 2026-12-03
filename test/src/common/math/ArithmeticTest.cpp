#include "ffcl/common/math/Arithmetic.hpp"

#include <gtest/gtest.h>

#include <limits>

template <typename T>
concept has_abs = requires(const T& value) {
    ffcl::common::abs(value);
};

TEST(ArithmeticTest, AbsTest) {
    // Test for integer type
    ASSERT_EQ(ffcl::common::abs(-1), 1);
    ASSERT_EQ(ffcl::common::abs(0), 0);
    ASSERT_EQ(ffcl::common::abs(1), 1);

    // Test for floating point type
    ASSERT_EQ(ffcl::common::abs(-1.0), 1.0);
    ASSERT_EQ(ffcl::common::abs(0.0), 0.0);
    ASSERT_EQ(ffcl::common::abs(1.0), 1.0);

    // a non-arithmetic type is rejected at compile time (it used to throw at run time)
    static_assert(!has_abs<const char*> && has_abs<int> && has_abs<double>);
}

TEST(ArithmeticTest, DivisionTest) {
    // Test for integer type
    ASSERT_EQ(ffcl::common::division(10, 2), 5);
    ASSERT_EQ(ffcl::common::division(10, 3), 3);
    ASSERT_EQ(ffcl::common::division(10, 0), 0);

    // Test for floating point type
    ASSERT_NEAR(ffcl::common::division(10.0, 2.0), 5.0, std::numeric_limits<double>::epsilon());
    ASSERT_NEAR(ffcl::common::division(10.0, 3.0), 3.3333333333333333, 1e-14);
    ASSERT_EQ(ffcl::common::division(10.0, 0.0), 0.0);
}

int main(int argc, char** argv) {
    testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
