// The distribution wrappers: their interface and the constraints a caller can rely on. A statistical bias
// test would be flaky at the sample sizes a unit test can afford, so the checks here are the range, the
// determinism of a fixed seed, reproducibility across fresh threads, and the degenerate parameter cases.

#include <gtest/gtest.h>

#include "ffcl/common/math/random/Distributions.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <thread>
#include <vector>

namespace {

using ffcl::common::math::random::normal_distribution;
using ffcl::common::math::random::uniform_distribution;

// A fresh thread has a fresh thread-local engine, so the first seeded call starts the sequence from the
// seed. Two fresh threads with the same seed therefore produce the same sequence.
template <typename Value, typename MakeDistribution>
auto seeded_sequence(const MakeDistribution& make_distribution, std::size_t seed, std::size_t length)
    -> std::vector<Value> {
    auto values = std::vector<Value>{};

    auto worker = std::thread([&values, &make_distribution, seed, length] {
        auto distribution = make_distribution();
        for (std::size_t index = 0; index < length; ++index) {
            values.push_back(distribution(seed));
        }
    });
    worker.join();

    return values;
}

auto make_uniform_integer() -> uniform_distribution<int> {
    return uniform_distribution<int>(0, 100);
}

auto make_normal_integer() -> normal_distribution<int> {
    return normal_distribution<int>(10, 1);
}

TEST(DistributionsTest, UniformIntegerStaysInsideTheClosedRange) {
    auto distribution = uniform_distribution<int>(3, 7);

    for (std::size_t index = 0; index < 1000; ++index) {
        const auto value = distribution();
        EXPECT_GE(value, 3);
        EXPECT_LE(value, 7);
    }
}

TEST(DistributionsTest, UniformRealStaysInsideTheHalfOpenRange) {
    auto distribution = uniform_distribution<double>(-1.5, 2.5);

    for (std::size_t index = 0; index < 1000; ++index) {
        const auto value = distribution();
        EXPECT_GE(value, -1.5);
        EXPECT_LT(value, 2.5);
    }
}

TEST(DistributionsTest, UniformWithEqualBoundsIsConstant) {
    auto integer_distribution = uniform_distribution<int>(4, 4);
    auto real_distribution    = uniform_distribution<float>(1.25F, 1.25F);

    for (std::size_t index = 0; index < 20; ++index) {
        EXPECT_EQ(integer_distribution(), 4);
        EXPECT_FLOAT_EQ(real_distribution(), 1.25F);
    }
}

TEST(DistributionsTest, AFixedSeedIsReproducibleInAFreshThread) {
    auto first  = seeded_sequence<int>(make_uniform_integer, 1234, 32);
    auto second = seeded_sequence<int>(make_uniform_integer, 1234, 32);

    EXPECT_EQ(first, second);
}

TEST(DistributionsTest, DifferentSeedsGiveDifferentSequences) {
    auto first  = seeded_sequence<int>(make_uniform_integer, 1, 32);
    auto second = seeded_sequence<int>(make_uniform_integer, 2, 32);

    EXPECT_NE(first, second);
}

TEST(DistributionsTest, TheSeededAndUnseededCallsShareTheInterface) {
    auto distribution = uniform_distribution<int>(0, 10);

    const auto unseeded = distribution();
    const auto seeded   = distribution(std::size_t{7});

    EXPECT_GE(unseeded, 0);
    EXPECT_LE(unseeded, 10);
    EXPECT_GE(seeded, 0);
    EXPECT_LE(seeded, 10);
}

TEST(DistributionsTest, NormalRealValuesAreFiniteAndNearTheMean) {
    auto distribution = normal_distribution<float>(10.0F, 2.0F);

    for (std::size_t index = 0; index < 1000; ++index) {
        const auto value = distribution();
        EXPECT_TRUE(std::isfinite(value));
        // ten standard deviations: a bound, not a statistical assertion
        EXPECT_GE(value, 10.0 - 10.0 * 2.0);
        EXPECT_LE(value, 10.0 + 10.0 * 2.0);
    }
}

TEST(DistributionsTest, NormalIntegerIsABinomialWithTheTrialsAsItsUpperBound) {
    auto distribution = normal_distribution<int>(10, 1);

    for (std::size_t index = 0; index < 1000; ++index) {
        const auto value = distribution();
        EXPECT_GE(value, 0);
        EXPECT_LE(value, 10);
    }
}

TEST(DistributionsTest, AZeroSuccessRateGivesNoSuccess) {
    auto distribution = normal_distribution<int>(10, 0);

    for (std::size_t index = 0; index < 100; ++index) {
        EXPECT_EQ(distribution(), 0);
    }
}

TEST(DistributionsTest, ACertainSuccessRateGivesEveryTrial) {
    auto distribution = normal_distribution<int>(10, 1);

    for (std::size_t index = 0; index < 100; ++index) {
        EXPECT_EQ(distribution(), 10);
    }
}

TEST(DistributionsTest, ZeroTrialsGiveZero) {
    auto distribution = normal_distribution<int>(0, 1);

    for (std::size_t index = 0; index < 20; ++index) {
        EXPECT_EQ(distribution(), 0);
    }
}

TEST(DistributionsTest, ANormalIntegerSeedIsReproducible) {
    auto first  = seeded_sequence<int>(make_normal_integer, 99, 32);
    auto second = seeded_sequence<int>(make_normal_integer, 99, 32);

    EXPECT_EQ(first, second);
}

TEST(DistributionsTest, ASmallStandardDeviationStaysNearTheMean) {
    auto distribution = normal_distribution<float>(3.5F, 1e-3F);

    for (std::size_t index = 0; index < 100; ++index) {
        EXPECT_NEAR(distribution(), 3.5F, 1e-2F);
    }
}

}  // namespace
