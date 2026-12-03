#include "ffcl/common/math/Comparison.hpp"

#include <gtest/gtest.h>

#include <limits>
#include <vector>

TEST(ComparisonTest, EqualityTest) {
    // Test for integer type
    ASSERT_TRUE(ffcl::common::equality(1, 1));
    ASSERT_TRUE(ffcl::common::equality(-1, -1));
    ASSERT_FALSE(ffcl::common::equality(1, -1));

    // Test for floating point type
    ASSERT_TRUE(ffcl::common::equality(1.0, 1.0));

    ASSERT_TRUE(ffcl::common::equality(-1.0, -1.0));
    // The function allows slippage of std::numeric_limits<double>::epsilon()
    ASSERT_TRUE(ffcl::common::equality(1.0, 1.0 + std::numeric_limits<double>::epsilon()));

    ASSERT_TRUE(ffcl::common::equality(1.0, 1.0 - std::numeric_limits<double>::epsilon()));
    // 2 * std::numeric_limits<double>::epsilon() is too much slippage
    ASSERT_FALSE(
        ffcl::common::equality(1.0,
                               1.0 + std::numeric_limits<double>::epsilon() + std::numeric_limits<double>::epsilon()));

    ASSERT_FALSE(
        ffcl::common::equality(1.0,
                               1.0 - std::numeric_limits<double>::epsilon() - std::numeric_limits<double>::epsilon()));

    ASSERT_TRUE(ffcl::common::equality(1.0f, 1.0f + std::numeric_limits<float>::epsilon()));

    ASSERT_TRUE(ffcl::common::equality(1.0f, 1.0f - std::numeric_limits<float>::epsilon()));

    ASSERT_FALSE(
        ffcl::common::equality(1.0f,
                               1.0f + std::numeric_limits<float>::epsilon() + std::numeric_limits<float>::epsilon()));

    ASSERT_FALSE(
        ffcl::common::equality(1.0f,
                               1.0f - std::numeric_limits<float>::epsilon() - std::numeric_limits<float>::epsilon()));

    ASSERT_FALSE(ffcl::common::equality(std::numeric_limits<float>::min(), std::numeric_limits<float>::max()));
}

TEST(ComparisonTest, InequalityTest) {
    // Test for integer type
    ASSERT_FALSE(ffcl::common::inequality(1, 1));
    ASSERT_FALSE(ffcl::common::inequality(-1, -1));
    ASSERT_TRUE(ffcl::common::inequality(1, -1));

    // Test for floating-point types
    ASSERT_FALSE(ffcl::common::inequality(1.0, 1.0));
    ASSERT_FALSE(ffcl::common::inequality(-1.0, -1.0));

    // Test with epsilon for double
    ASSERT_FALSE(ffcl::common::inequality(1.0, 1.0 + std::numeric_limits<double>::epsilon()));
    ASSERT_FALSE(ffcl::common::inequality(1.0, 1.0 - std::numeric_limits<double>::epsilon()));
    ASSERT_TRUE(ffcl::common::inequality(1.0, 1.0 + 2 * std::numeric_limits<double>::epsilon()));
    ASSERT_TRUE(ffcl::common::inequality(1.0, 1.0 - 2 * std::numeric_limits<double>::epsilon()));

    // Test with epsilon for float
    ASSERT_FALSE(ffcl::common::inequality(1.0f, 1.0f + std::numeric_limits<float>::epsilon()));
    ASSERT_FALSE(ffcl::common::inequality(1.0f, 1.0f - std::numeric_limits<float>::epsilon()));
    ASSERT_TRUE(ffcl::common::inequality(1.0f, 1.0f + 2 * std::numeric_limits<float>::epsilon()));
    ASSERT_TRUE(ffcl::common::inequality(1.0f, 1.0f - 2 * std::numeric_limits<float>::epsilon()));

    // Test with extreme values
    ASSERT_TRUE(ffcl::common::inequality(std::numeric_limits<float>::min(), std::numeric_limits<float>::max()));
    ASSERT_TRUE(ffcl::common::inequality(std::numeric_limits<double>::min(), std::numeric_limits<double>::max()));
}

TEST(ComparisonTest, AreContainersEqualTest) {
    // Test for integral datastruct
    std::vector<int> a{1, 2, 3, 4, 5};
    std::vector<int> b{1, 2, 3, 4, 5};
    std::vector<int> c{1, 2, 3, 4, 6};
    ASSERT_TRUE(ffcl::common::are_containers_equal(a, b));
    ASSERT_TRUE(!ffcl::common::are_containers_equal(a, c));

    // Test for floating-point datastruct with tolerance
    std::vector<float> d{1.0f, 2.0f, 3.0f, 4.0f, 5.0f};
    std::vector<float> e{1.0f, 2.0f, 3.0f, 4.0f, 5.000001f};
    std::vector<float> f{1.0f, 2.0f, 3.0f, 4.0f, 6.0f};
    ASSERT_TRUE(ffcl::common::are_containers_equal(d, e, 0.00001f));
    ASSERT_TRUE(!ffcl::common::are_containers_equal(d, f, 0.00001f));

    // Test for datastruct of other types (unsupported)
    std::vector<char> g{'a', 'b', 'c', 'd', 'e'};
    std::vector<char> h{'a', 'b', 'c', 'd', 'e'};
    std::vector<char> i{'a', 'b', 'c', 'd', 'f'};
    // different sizes are never equal
    ASSERT_TRUE(!ffcl::common::are_containers_equal(a, std::vector<int>{1, 2, 3}));
    ASSERT_TRUE(ffcl::common::are_containers_equal(g, h));
    ASSERT_TRUE(!ffcl::common::are_containers_equal(g, i));
}

int main(int argc, char** argv) {
    testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
