// The random distributions: their range and their reproducibility. A statistical bias test would be flaky, so
// the interface and the constraints are checked instead.

#include <gtest/gtest.h>

#include "ffcl/common/math/random/Distributions.hpp"

#include <cmath>
#include <cstddef>
#include <limits>
#include <thread>
#include <vector>

namespace {

using namespace ffcl::common::math::random;

template <typename DataType>
auto uniform_sequence(std::size_t seed, std::size_t length) -> std::vector<DataType> {
    auto distribution = uniform_distribution<DataType>{DataType{0}, DataType{10}};
    auto values       = std::vector<DataType>{};
    values.reserve(length);

    for (std::size_t index = 0; index < length; ++index) {
        values.push_back(distribution(seed));
    }
    return values;
}

template <typename DataType>
auto normal_sequence(std::size_t seed, std::size_t length) -> std::vector<DataType> {
    auto distribution = normal_distribution<DataType>{DataType{5}, DataType{2}};
    auto values       = std::vector<DataType>{};
    values.reserve(length);

    for (std::size_t index = 0; index < length; ++index) {
        values.push_back(distribution(seed));
    }
    return values;
}

template <typename Function>
auto in_a_fresh_thread(const Function& function) {
    auto result = decltype(function()){};
    auto thread = std::thread([&] { result = function(); });
    thread.join();
    return result;
}

TEST(DistributionsTest, UniformIntegralValuesStayInsideTheClosedRange) {
    auto distribution = uniform_distribution<int>{-3, 4};

    for (std::size_t draw = 0; draw < 1000; ++draw) {
        const auto value = distribution();
        EXPECT_GE(value, -3);
        EXPECT_LE(value, 4);
    }
}

TEST(DistributionsTest, UniformFloatingValuesStayInsideTheHalfOpenRange) {
    auto distribution = uniform_distribution<float>{-1.0f, 1.0f};

    for (std::size_t draw = 0; draw < 1000; ++draw) {
        const auto value = distribution();
        EXPECT_GE(value, -1.0f);
        EXPECT_LT(value, 1.0f);
    }
}

TEST(DistributionsTest, UniformSinglePointRangeReturnsThatPoint) {
    auto distribution = uniform_distribution<int>{7, 7};

    for (std::size_t draw = 0; draw < 10; ++draw) {
        EXPECT_EQ(distribution(), 7);
    }
}

// A fixed seed gives the same sequence in a fresh thread, and a different seed gives a different one.
TEST(DistributionsTest, UniformSequenceIsReproducibleFromASeed) {
    const auto first  = in_a_fresh_thread([] { return uniform_sequence<int>(1234, 32); });
    const auto second = in_a_fresh_thread([] { return uniform_sequence<int>(1234, 32); });
    const auto other  = in_a_fresh_thread([] { return uniform_sequence<int>(4321, 32); });

    EXPECT_EQ(first, second);
    EXPECT_NE(first, other);
}

TEST(DistributionsTest, NormalSequenceIsReproducibleFromASeed) {
    const auto first  = in_a_fresh_thread([] { return normal_sequence<float>(1234, 32); });
    const auto second = in_a_fresh_thread([] { return normal_sequence<float>(1234, 32); });
    const auto other  = in_a_fresh_thread([] { return normal_sequence<float>(4321, 32); });

    EXPECT_EQ(first, second);
    EXPECT_NE(first, other);

    for (const auto value : first) {
        EXPECT_TRUE(std::isfinite(value));
    }
}

// The integral normal distribution is a binomial one: `n_trials` draws with `success_rate`.
TEST(DistributionsTest, IntegralNormalValuesStayInsideTheTrialCount) {
    auto distribution = normal_distribution<int>{10, 0.25};

    for (std::size_t draw = 0; draw < 1000; ++draw) {
        const auto value = distribution();
        EXPECT_GE(value, 0);
        EXPECT_LE(value, 10);
    }
}

TEST(DistributionsTest, NormalSequenceIsFinite) {
    const auto values = in_a_fresh_thread([] { return normal_sequence<float>(99, 100); });

    for (const auto value : values) {
        EXPECT_TRUE(std::isfinite(value));
    }
}

}  // namespace

int main(int argc, char** argv) {
    testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
