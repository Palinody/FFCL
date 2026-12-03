#include "ffcl/common/math/Infinity.hpp"

#include <gtest/gtest.h>

#include <cstddef>
#include <limits>

// The sentinel is the largest representable value of the type: `numeric_limits<T>::infinity()` for floating point,
// and the maximum for integral types, where `infinity()` would be 0 and every sentinel comparison would silently
// become a comparison against zero.
TEST(InfinityTest, FloatingPointIsInfinity) {
    EXPECT_EQ(ffcl::common::infinity<float>(), std::numeric_limits<float>::infinity());
    EXPECT_EQ(ffcl::common::infinity<double>(), std::numeric_limits<double>::infinity());
}

TEST(InfinityTest, IntegralIsTheMaximum) {
    EXPECT_EQ(ffcl::common::infinity<int>(), std::numeric_limits<int>::max());
    EXPECT_EQ(ffcl::common::infinity<std::size_t>(), std::numeric_limits<std::size_t>::max());

    // the point of the distinction: the sentinel must exceed every real value of the type
    EXPECT_GT(ffcl::common::infinity<int>(), 0);
    EXPECT_GT(ffcl::common::infinity<std::size_t>(), std::size_t{0});
}

int main(int argc, char** argv) {
    testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
