// The "no value yet" marker lives in its own header now, so this test includes only that one: it also
// proves the header is self-contained.
#include <gtest/gtest.h>

#include "ffcl/common/math/Infinity.hpp"

#include <cstddef>
#include <limits>

TEST(InfinityTest, IntegralTypesUseTheLargestValue) {
    // numeric_limits<T>::infinity() is 0 for integral types, which silently turned every sentinel
    // comparison into a comparison against zero.
    EXPECT_EQ(ffcl::common::infinity<int>(), std::numeric_limits<int>::max());
    EXPECT_EQ(ffcl::common::infinity<std::size_t>(), std::numeric_limits<std::size_t>::max());

    EXPECT_NE(ffcl::common::infinity<std::size_t>(), 0u);
    // the index sentinel must not match sample 0
    EXPECT_NE(ffcl::common::infinity<std::size_t>(), std::size_t{0});
}

TEST(InfinityTest, FloatingPointTypesUseTheInfinity) {
    EXPECT_EQ(ffcl::common::infinity<float>(), std::numeric_limits<float>::infinity());
    EXPECT_EQ(ffcl::common::infinity<double>(), std::numeric_limits<double>::infinity());
}
