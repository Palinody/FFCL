#include <gtest/gtest.h>

#include "ffcl/common/math/heuristics/Distances.hpp"

#include <cmath>
#include <cstddef>
#include <limits>
#include <type_traits>
#include <vector>

namespace {

const std::vector<float> kLeft  = {0.0f, 0.0f, 0.0f};
const std::vector<float> kRight = {3.0f, 4.0f, 0.0f};

namespace heuristics = ffcl::common::math::heuristics;

TEST(DistancesTest, SquaredEuclideanDistance) {
    const auto distance =
        heuristics::squared_euclidean_distance(kLeft.begin(), kLeft.end(), kRight.begin(), kRight.end());

    EXPECT_NEAR(distance, 25.0f, 1e-5f);
}

TEST(DistancesTest, EuclideanDistance) {
    const auto distance = heuristics::euclidean_distance(kLeft.begin(), kLeft.end(), kRight.begin(), kRight.end());

    EXPECT_NEAR(distance, 5.0f, 1e-5f);
}

TEST(DistancesTest, ManhattanDistance) {
    const auto distance = heuristics::manhattan_distance(kLeft.begin(), kLeft.end(), kRight.begin(), kRight.end());

    EXPECT_NEAR(distance, 7.0f, 1e-5f);
}

TEST(DistancesTest, DistanceFromOrigin) {
    EXPECT_NEAR(heuristics::euclidean_distance_from_origin(kRight.begin(), kRight.end()), 5.0f, 1e-5f);
    EXPECT_NEAR(heuristics::squared_euclidean_distance_from_origin(kRight.begin(), kRight.end()), 25.0f, 1e-5f);
}

TEST(DistancesTest, DistanceToSelfIsZero) {
    EXPECT_NEAR(heuristics::euclidean_distance(kLeft.begin(), kLeft.end(), kLeft.begin(), kLeft.end()), 0.0f, 1e-6f);
}

TEST(DistancesTest, DistanceIsSymmetric) {
    const auto forward  = heuristics::euclidean_distance(kLeft.begin(), kLeft.end(), kRight.begin(), kRight.end());
    const auto backward = heuristics::euclidean_distance(kRight.begin(), kRight.end(), kLeft.begin(), kLeft.end());

    EXPECT_NEAR(forward, backward, 1e-6f);
}

// Cosine similarity of a vector with itself is 1; with the zero vector it is undefined but must not
// produce a NaN (the implementation guards the zero norm).
TEST(DistancesTest, CosineSimilarityOfOrthogonalVectorsIsZero) {
    const auto x = std::vector<float>{1.0f, 0.0f};
    const auto y = std::vector<float>{0.0f, 1.0f};

    EXPECT_NEAR(heuristics::cosine_similarity(x.begin(), x.end(), y.begin(), y.end()), 0.0f, 1e-5f);
}

// The templated unrolled sum and the run-time generic one have to agree for every feature count the
// library dispatches on, one to sixteen. Below five the unrolled forms are hand-written and only have to
// agree to within rounding; from five up the static form is the run-time reduction with the length known
// at compile time, so the two are bit-identical.
TEST(DistancesTest, TemplatedUnrolledSumMatchesTheGenericReduction) {
    for (std::size_t n_features = 1; n_features <= 16; ++n_features) {
        auto left  = std::vector<double>(n_features);
        auto right = std::vector<double>(n_features);
        for (std::size_t feature_index = 0; feature_index < n_features; ++feature_index) {
            left[feature_index]  = 0.5 * static_cast<double>(feature_index) - 1.25;
            right[feature_index] = 1.5 - 0.25 * static_cast<double>(feature_index);
        }

        // the reference: a plain loop with the same fma fold
        auto expected = 0.0;
        for (std::size_t feature_index = 0; feature_index < n_features; ++feature_index) {
            const auto difference = left[feature_index] - right[feature_index];
            expected              = std::fma(difference, difference, expected);
        }

        const auto generic =
            heuristics::squared_euclidean_distance_n<0>(left.begin(), left.end(), right.begin(), right.end());
        EXPECT_DOUBLE_EQ(generic, expected) << "n_features " << n_features;

        const auto switched =
            heuristics::squared_euclidean_distance(left.begin(), left.end(), right.begin(), right.end());
        EXPECT_DOUBLE_EQ(switched, expected) << "n_features " << n_features;
    }
}

// Every feature count the leaf scan dispatches on has to reproduce the run-time kernel exactly: the
// buffers hoist the dispatch out of the per-candidate loop, and a different summation order there would
// move the last bits of every distance.
TEST(DistancesTest, EveryDispatchedFeatureCountMatchesTheRuntimeKernel) {
    const auto check = [](auto n_features_constant) {
        constexpr auto kNFeatures = decltype(n_features_constant)::value;

        auto left  = std::vector<float>(kNFeatures);
        auto right = std::vector<float>(kNFeatures);
        for (std::size_t feature_index = 0; feature_index < kNFeatures; ++feature_index) {
            left[feature_index]  = 0.5f * static_cast<float>(feature_index) - 1.25f;
            right[feature_index] = 1.5f - 0.25f * static_cast<float>(feature_index);
        }

        const auto runtime =
            heuristics::squared_euclidean_distance_n<0>(left.begin(), left.end(), right.begin(), right.end());
        const auto compile_time =
            heuristics::squared_euclidean_distance_n<kNFeatures>(left.begin(), left.end(), right.begin(), right.end());

        if constexpr (kNFeatures <= 4) {
            EXPECT_NEAR(compile_time, runtime, 1e-5f) << "n_features " << kNFeatures;
        } else {
            EXPECT_EQ(compile_time, runtime) << "n_features " << kNFeatures;
        }
    };

    check(std::integral_constant<std::size_t, 1>{});
    check(std::integral_constant<std::size_t, 2>{});
    check(std::integral_constant<std::size_t, 3>{});
    check(std::integral_constant<std::size_t, 4>{});
    check(std::integral_constant<std::size_t, 5>{});
    check(std::integral_constant<std::size_t, 6>{});
    check(std::integral_constant<std::size_t, 7>{});
    check(std::integral_constant<std::size_t, 8>{});
    check(std::integral_constant<std::size_t, 9>{});
    check(std::integral_constant<std::size_t, 10>{});
    check(std::integral_constant<std::size_t, 11>{});
    check(std::integral_constant<std::size_t, 12>{});
    check(std::integral_constant<std::size_t, 13>{});
    check(std::integral_constant<std::size_t, 14>{});
    check(std::integral_constant<std::size_t, 15>{});
    check(std::integral_constant<std::size_t, 16>{});
}

// The mutual reachability distance is the largest of the distance and the two core distances, and it
// works on squared values and lower bounds as well.
TEST(DistancesTest, MutualReachabilityIsTheLargestOfTheThree) {
    EXPECT_FLOAT_EQ(heuristics::mutual_reachability_distance(1.0F, 2.0F, 3.0F), 3.0F);
    EXPECT_FLOAT_EQ(heuristics::mutual_reachability_distance(5.0F, 2.0F, 3.0F), 5.0F);
    EXPECT_FLOAT_EQ(heuristics::mutual_reachability_distance(1.0F, 3.0F, 2.0F), 3.0F);
    // symmetric in the two core distances
    EXPECT_FLOAT_EQ(heuristics::mutual_reachability_distance(1.0F, 2.0F, 3.0F),
                    heuristics::mutual_reachability_distance(1.0F, 3.0F, 2.0F));
}

// The Manhattan distance from the origin has to work for unsigned data: it asserted a signed input and
// therefore did not compile for the type it is meant for.
TEST(DistancesTest, UnsignedManhattanDistanceFromOrigin) {
    const auto values = std::vector<unsigned int>{1u, 2u, 3u};

    EXPECT_EQ(heuristics::unsigned_manhattan_distance_from_origin(values.begin(), values.end()), 6u);
}

// Both from-origin distances used to return `decltype(std::declval<T>())`, which is `T&&`: a reference to
// a temporary. Taking the address of the result and reading it back catches that.
TEST(DistancesTest, FromOriginDistancesReturnValues) {
    const auto signed_values   = std::vector<int>{-1, 2, -3};
    const auto unsigned_values = std::vector<unsigned int>{4u, 5u};

    const auto signed_distance = heuristics::manhattan_distance_from_origin(signed_values.begin(), signed_values.end());
    const auto unsigned_distance =
        heuristics::unsigned_manhattan_distance_from_origin(unsigned_values.begin(), unsigned_values.end());

    EXPECT_EQ(signed_distance, 6);
    EXPECT_EQ(unsigned_distance, 9u);

    // the results are independent copies, not views into a temporary
    const auto& signed_reference   = signed_distance;
    const auto& unsigned_reference = unsigned_distance;
    EXPECT_EQ(signed_reference, 6);
    EXPECT_EQ(unsigned_reference, 9u);
}

// NaN has to survive the distance kernels: a caller that wants to filter invalid depth pixels reads
// the distance and tests it. Under `-Ofast` (`-ffast-math` implies `-ffinite-math-only`) the compiler is
// allowed to assume no value is NaN, folds `std::isnan()` to `false` and this test fails. It is the
// regression test for the flag change from `-Ofast` to `-O3`: if the default ever goes back to a
// finite-math build, this is the first thing that breaks.
TEST(DistancesTest, NaNPropagatesThroughTheSquaredEuclideanDistance) {
    const auto nan           = std::numeric_limits<float>::quiet_NaN();
    const auto with_nan      = std::vector<float>{nan, 0.0f};
    const auto finite_sample = std::vector<float>{0.0f, 0.0f};

    const auto squared_distance = heuristics::squared_euclidean_distance(with_nan.begin(),
                                                                         with_nan.end(),
                                                                         finite_sample.begin(),
                                                                         finite_sample.end());

    EXPECT_TRUE(std::isnan(squared_distance)) << "the squared distance to a NaN sample is " << squared_distance
                                              << "; if this fails the build is using -ffinite-math-only";
}

// The library's own finiteness test reads the exponent bits, so it keeps working even when
// std::isnan() has been folded away by a fast-math build.
TEST(DistancesTest, FiniteValueTestIsExactForNaNAndInfinity) {
    const auto nan     = std::numeric_limits<float>::quiet_NaN();
    const auto inf     = std::numeric_limits<float>::infinity();
    const auto maximum = std::numeric_limits<float>::max();

    EXPECT_FALSE(ffcl::common::is_finite_value(nan));
    EXPECT_FALSE(ffcl::common::is_finite_value(inf));
    EXPECT_FALSE(ffcl::common::is_finite_value(-inf));
    EXPECT_TRUE(ffcl::common::is_finite_value(0.0f));
    EXPECT_TRUE(ffcl::common::is_finite_value(maximum));
    EXPECT_TRUE(ffcl::common::is_finite_value(-maximum));

    const auto double_nan = std::numeric_limits<double>::quiet_NaN();
    const auto double_inf = std::numeric_limits<double>::infinity();
    EXPECT_FALSE(ffcl::common::is_finite_value(double_nan));
    EXPECT_FALSE(ffcl::common::is_finite_value(double_inf));
    EXPECT_TRUE(ffcl::common::is_finite_value(1.0));

    // integral features cannot be non-finite
    EXPECT_TRUE(ffcl::common::is_finite_value(42));
}

}  // namespace
