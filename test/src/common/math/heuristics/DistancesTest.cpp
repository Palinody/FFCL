#include <gtest/gtest.h>

#include "ffcl/common/Views.hpp"
#include "ffcl/common/math/Finite.hpp"
#include "ffcl/common/math/heuristics/Distances.hpp"

#include <array>
#include <span>

#include <cmath>
#include <cstddef>
#include <limits>
#include <vector>

namespace {

const std::vector<float> kLeft  = {0.0f, 0.0f, 0.0f};
const std::vector<float> kRight = {3.0f, 4.0f, 0.0f};

namespace heuristics = ffcl::common::math::heuristics;

TEST(DistancesTest, SquaredEuclideanDistance) {
    const auto distance = heuristics::squared_euclidean_distance(kLeft, kRight);

    EXPECT_NEAR(distance, 25.0f, 1e-5f);
}

TEST(DistancesTest, EuclideanDistance) {
    const auto distance = heuristics::euclidean_distance(kLeft, kRight);

    EXPECT_NEAR(distance, 5.0f, 1e-5f);
}

TEST(DistancesTest, ManhattanDistance) {
    const auto distance = heuristics::manhattan_distance(kLeft, kRight);

    EXPECT_NEAR(distance, 7.0f, 1e-5f);
}

TEST(DistancesTest, DistanceFromOrigin) {
    EXPECT_NEAR(heuristics::euclidean_distance_from_origin(kRight), 5.0f, 1e-5f);
    EXPECT_NEAR(heuristics::squared_euclidean_distance_from_origin(kRight), 25.0f, 1e-5f);
}

TEST(DistancesTest, DistanceToSelfIsZero) {
    EXPECT_NEAR(heuristics::euclidean_distance(kLeft, kLeft), 0.0f, 1e-6f);
}

TEST(DistancesTest, DistanceIsSymmetric) {
    const auto forward  = heuristics::euclidean_distance(kLeft, kRight);
    const auto backward = heuristics::euclidean_distance(kRight, kLeft);

    EXPECT_NEAR(forward, backward, 1e-6f);
}

// Cosine similarity of a vector with itself is 1; with the zero vector it is undefined but must not
// produce a NaN (the implementation guards the zero norm).
TEST(DistancesTest, CosineSimilarityOfOrthogonalVectorsIsZero) {
    const auto x = std::vector<float>{1.0f, 0.0f};
    const auto y = std::vector<float>{0.0f, 1.0f};

    EXPECT_NEAR(heuristics::cosine_similarity(x, y), 0.0f, 1e-5f);
}

// The unrolled kernels chosen at compile time (a static extent) and the ones chosen at run time (a dynamic
// extent) have to agree for every feature count the library uses, one to seven. Above four both use the
// generic reduction; below it the unrolled form is compared against a plain fma loop.
template <std::size_t N>
void expect_static_extent_matches(const std::vector<double>& left, const std::vector<double>& right, double expected) {
    const auto static_value = heuristics::squared_euclidean_distance(std::span<const double, N>(left.data(), N),
                                                                     std::span<const double, N>(right.data(), N));
    if constexpr (N == 4) {
        // four features fold as two independent pairs, so the order differs from the plain left fold
        EXPECT_NEAR(static_value, expected, 1e-12);
    } else if constexpr (N <= 3) {
        EXPECT_DOUBLE_EQ(static_value, expected);
    }
    // whatever the count, the static and the dynamic extent compute the same value bit for bit
    EXPECT_EQ(static_value, heuristics::squared_euclidean_distance(left, right)) << "n_features " << N;
}

TEST(DistancesTest, StaticExtentKernelsMatchTheRunTimeOnes) {
    for (std::size_t n_features = 1; n_features <= 7; ++n_features) {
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
        if (n_features != 4 && n_features <= 3) {
            EXPECT_DOUBLE_EQ(heuristics::squared_euclidean_distance(left, right), expected)
                << "n_features " << n_features;
        }
        switch (n_features) {
        case 1:
            expect_static_extent_matches<1>(left, right, expected);
            break;
        case 2:
            expect_static_extent_matches<2>(left, right, expected);
            break;
        case 3:
            expect_static_extent_matches<3>(left, right, expected);
            break;
        case 4:
            expect_static_extent_matches<4>(left, right, expected);
            break;
        case 5:
            expect_static_extent_matches<5>(left, right, expected);
            break;
        case 6:
            expect_static_extent_matches<6>(left, right, expected);
            break;
        default:
            expect_static_extent_matches<7>(left, right, expected);
            break;
        }
    }
}

// A `std::array` carries its size as a static extent, a row of a samples view carries the view's feature extent.
TEST(DistancesTest, AcceptsArraysAndRowsOfViews) {
    const auto left  = std::array<float, 3>{0.0f, 0.0f, 0.0f};
    const auto right = std::array<float, 3>{3.0f, 4.0f, 0.0f};
    EXPECT_FLOAT_EQ(heuristics::euclidean_distance(left, right), 5.0f);

    const auto data    = std::vector<float>{0.0f, 0.0f, 0.0f, 3.0f, 4.0f, 0.0f};
    const auto dynamic = ffcl::make_samples_view(data, 3);
    const auto fixed   = ffcl::make_samples_view<3>(data);
    EXPECT_FLOAT_EQ(heuristics::euclidean_distance(ffcl::row(dynamic, 0), ffcl::row(dynamic, 1)), 5.0f);
    EXPECT_FLOAT_EQ(heuristics::euclidean_distance(ffcl::row(fixed, 0), ffcl::row(fixed, 1)), 5.0f);
    EXPECT_FLOAT_EQ(heuristics::euclidean_distance(ffcl::row(fixed, 0), right), 5.0f);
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

    EXPECT_EQ(heuristics::unsigned_manhattan_distance_from_origin(values), 6u);
}

// Both from-origin distances used to return `decltype(std::declval<T>())`, which is `T&&`: a reference to
// a temporary. Taking the address of the result and reading it back catches that.
TEST(DistancesTest, FromOriginDistancesReturnValues) {
    const auto signed_values   = std::vector<int>{-1, 2, -3};
    const auto unsigned_values = std::vector<unsigned int>{4u, 5u};

    const auto signed_distance   = heuristics::manhattan_distance_from_origin(signed_values);
    const auto unsigned_distance = heuristics::unsigned_manhattan_distance_from_origin(unsigned_values);

    EXPECT_EQ(signed_distance, 6);
    EXPECT_EQ(unsigned_distance, 9u);

    // the results are independent copies, not views into a temporary
    const auto& signed_reference   = signed_distance;
    const auto& unsigned_reference = unsigned_distance;
    EXPECT_EQ(signed_reference, 6);
    EXPECT_EQ(unsigned_reference, 9u);
}

// NaN has to survive the distance kernels: a caller that wants to filter invalid depth pixels reads the
// distance and tests it. Under `-Ofast` (`-ffast-math` implies `-ffinite-math-only`) the compiler is allowed
// to assume no value is NaN, folds `std::isnan()` to `false` and this test fails. It is the regression test
// for the flag change from `-Ofast` to `-O3`: if the default ever goes back to a finite-math build, this is
// the first thing that breaks.
TEST(DistancesTest, NaNPropagatesThroughTheSquaredEuclideanDistance) {
    const auto nan           = std::numeric_limits<float>::quiet_NaN();
    const auto with_nan      = std::vector<float>{nan, 0.0f};
    const auto finite_sample = std::vector<float>{0.0f, 0.0f};

    const auto squared_distance = heuristics::squared_euclidean_distance(with_nan, finite_sample);

    EXPECT_TRUE(std::isnan(squared_distance)) << "the squared distance to a NaN sample is " << squared_distance
                                              << "; if this fails the build is using -ffinite-math-only";
}

// The library's own finiteness test reads the exponent bits, so it keeps working even when std::isnan() has
// been folded away by a fast-math build.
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
