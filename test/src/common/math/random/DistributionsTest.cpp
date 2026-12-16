// The random distributions: their range and their reproducibility. A statistical bias test would be flaky, so
// the interface and the constraints are checked instead.

#include <gtest/gtest.h>

#include "ffcl/common/math/random/Distributions.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

namespace {

using namespace ffcl::common::math::random;

template <typename DataType>
auto uniform_sequence(std::uint64_t seed, std::size_t length) -> std::vector<DataType> {
    auto engine       = make_engine(seed);
    auto distribution = uniform_distribution<DataType>{DataType{0}, DataType{10}};
    auto values       = std::vector<DataType>{};
    values.reserve(length);

    for (std::size_t index = 0; index < length; ++index) {
        values.push_back(distribution(engine));
    }
    return values;
}

template <typename DataType>
auto normal_sequence(std::uint64_t seed, std::size_t length) -> std::vector<DataType> {
    auto engine       = make_engine(seed);
    auto distribution = normal_distribution<DataType>{DataType{5}, DataType{2}};
    auto values       = std::vector<DataType>{};
    values.reserve(length);

    for (std::size_t index = 0; index < length; ++index) {
        values.push_back(distribution(engine));
    }
    return values;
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

// A seeded engine gives the same sequence every time, in the same thread: the draws took a seed instead of an engine,
// and the seed only reached the thread's engine on its first draw, so a second seeded sequence in the same thread
// continued the first one.
TEST(DistributionsTest, UniformSequenceIsReproducibleFromASeed) {
    const auto first = uniform_sequence<int>(1234, 32);
    // a sequence from another seed in between, in the same thread
    const auto other = uniform_sequence<int>(4321, 32);

    EXPECT_EQ(uniform_sequence<int>(1234, 32), first);
    EXPECT_NE(other, first);
}

TEST(DistributionsTest, NormalSequenceIsReproducibleFromASeed) {
    const auto first = normal_sequence<float>(1234, 32);

    EXPECT_EQ(normal_sequence<float>(1234, 32), first);
    EXPECT_NE(normal_sequence<float>(4321, 32), first);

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
    const auto values = normal_sequence<float>(99, 100);

    for (const auto value : values) {
        EXPECT_TRUE(std::isfinite(value));
    }
}

}  // namespace

int main(int argc, char** argv) {
    testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
