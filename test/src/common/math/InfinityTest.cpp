#include <gtest/gtest.h>

#include "ffcl/common/math/Infinity.hpp"

#include <cmath>
#include <cstddef>
#include <limits>

// `infinity<T>()` is the library's "no value yet" marker. For floating point types it is the type's
// infinity; for integral types, whose `std::numeric_limits<T>::infinity()` is 0, it is the type's largest
// value so that a sentinel comparison against it still means "nothing yet".
TEST(InfinityTest, FloatingPointTypesGiveTheirInfinity) {
    EXPECT_EQ(ffcl::common::infinity<float>(), std::numeric_limits<float>::infinity());
    EXPECT_EQ(ffcl::common::infinity<double>(), std::numeric_limits<double>::infinity());
}

TEST(InfinityTest, IntegralTypesGiveTheirLargestValue) {
    EXPECT_EQ(ffcl::common::infinity<int>(), std::numeric_limits<int>::max());
    EXPECT_EQ(ffcl::common::infinity<unsigned>(), std::numeric_limits<unsigned>::max());
    EXPECT_EQ(ffcl::common::infinity<std::size_t>(), std::numeric_limits<std::size_t>::max());
}

// The point of the integral case: every real distance is smaller than the marker, which was not true while
// it was 0.
TEST(InfinityTest, IntegralMarkerIsLargerThanEveryRealValue) {
    EXPECT_LT(std::size_t{0}, ffcl::common::infinity<std::size_t>());
    EXPECT_LT(std::size_t{1}, ffcl::common::infinity<std::size_t>());
    EXPECT_LT(std::numeric_limits<int>::max() - 1, ffcl::common::infinity<int>());
}

TEST(InfinityTest, FloatingPointMarkerIsLargerThanEveryFiniteValue) {
    EXPECT_LT(std::numeric_limits<float>::max(), ffcl::common::infinity<float>());
}
