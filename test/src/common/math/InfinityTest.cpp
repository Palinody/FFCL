#include "ffcl/common/math/Infinity.hpp"

#include <gtest/gtest.h>

#include <limits>

TEST(InfinityTest, InfinityTest) {
    // Test for integer type
    ASSERT_EQ(ffcl::common::infinity<int>(), std::numeric_limits<int>::infinity());

    // Test for floating point type
    ASSERT_EQ(ffcl::common::infinity<double>(), std::numeric_limits<double>::infinity());
}

int main(int argc, char** argv) {
    testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
