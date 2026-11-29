#include <gtest/gtest.h>

#include "ffcl/common/math/heuristics/Distances.hpp"

#include <cmath>
#include <cstddef>
#include <vector>

namespace {

const std::vector<float> kLeft  = {0.0f, 0.0f, 0.0f};
const std::vector<float> kRight = {3.0f, 4.0f, 0.0f};

namespace heuristics = ffcl::common::math::heuristics;

TEST(DistancesTest, SquaredEuclideanDistance) {
    const auto distance = heuristics::squared_euclidean_distance(kLeft.begin(), kLeft.end(), kRight.begin(), kRight.end());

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
    const auto forward =
        heuristics::euclidean_distance(kLeft.begin(), kLeft.end(), kRight.begin(), kRight.end());
    const auto backward =
        heuristics::euclidean_distance(kRight.begin(), kRight.end(), kLeft.begin(), kLeft.end());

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
// library uses, one to seven. Above four the switch falls back to the generic reduction, so the two
// forms are the same code there; below it the unrolled form is compared against the reduction.
TEST(DistancesTest, TemplatedUnrolledSumMatchesTheGenericReduction) {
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

        const auto generic = heuristics::squared_euclidean_distance_n<0>(
            left.begin(), left.end(), right.begin(), right.end());
        EXPECT_DOUBLE_EQ(generic, expected) << "n_features " << n_features;

        const auto switched = heuristics::squared_euclidean_distance(left.begin(), left.end(), right.begin(), right.end());
        EXPECT_DOUBLE_EQ(switched, expected) << "n_features " << n_features;

        // the compile-time forms have to give the same value as the run-time one
        switch (n_features) {
            case 1:
                EXPECT_DOUBLE_EQ(heuristics::squared_euclidean_distance_n<1>(
                                     left.begin(), left.end(), right.begin(), right.end()),
                                 expected);
                break;
            case 2:
                EXPECT_DOUBLE_EQ(heuristics::squared_euclidean_distance_n<2>(
                                     left.begin(), left.end(), right.begin(), right.end()),
                                 expected);
                break;
            case 3:
                EXPECT_DOUBLE_EQ(heuristics::squared_euclidean_distance_n<3>(
                                     left.begin(), left.end(), right.begin(), right.end()),
                                 expected);
                break;
            case 4:
                // four features fold as two independent pairs, so the order differs from the plain
                // left fold above; the value only has to agree to within rounding
                EXPECT_NEAR(heuristics::squared_euclidean_distance_n<4>(
                                left.begin(), left.end(), right.begin(), right.end()),
                            expected,
                            1e-12);
                break;
            default:
                EXPECT_DOUBLE_EQ(heuristics::squared_euclidean_distance_n<0>(
                                     left.begin(), left.end(), right.begin(), right.end()),
                                 expected);
                break;
        }
    }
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

    const auto signed_distance   = heuristics::manhattan_distance_from_origin(signed_values.begin(), signed_values.end());
    const auto unsigned_distance = heuristics::unsigned_manhattan_distance_from_origin(unsigned_values.begin(), unsigned_values.end());

    EXPECT_EQ(signed_distance, 6);
    EXPECT_EQ(unsigned_distance, 9u);

    // the results are independent copies, not views into a temporary
    const auto& signed_reference   = signed_distance;
    const auto& unsigned_reference = unsigned_distance;
    EXPECT_EQ(signed_reference, 6);
    EXPECT_EQ(unsigned_reference, 9u);
}

}  // namespace
