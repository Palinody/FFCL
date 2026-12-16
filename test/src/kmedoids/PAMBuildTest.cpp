// PAM's BUILD initialisation (`ffcl::pam::build`) against a brute-force greedy BUILD.
//
// BUILD picks the sample of least total deviation first, then, one at a time, the sample whose addition
// lowers the total deviation the most. The oracle recomputes the total deviation of every candidate set from
// scratch in double. Both entry points (from the samples, from a precomputed matrix) must agree with it and
// with each other, and the total deviation and the nearest distances they return must be the ones of the
// medoids they return.

#include <gtest/gtest.h>

#include "ffcl/datastruct/matrix/PairwiseDistanceMatrix.hpp"
#include "ffcl/kmedoids/PAMBuild.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

template <typename T>
auto distance(const std::vector<T>& data, std::size_t n_features, std::size_t left, std::size_t right) -> double {
    auto squared = 0.0;
    for (std::size_t feature = 0; feature < n_features; ++feature) {
        const auto difference = static_cast<double>(data[left * n_features + feature]) -
                                static_cast<double>(data[right * n_features + feature]);
        squared += difference * difference;
    }
    return std::sqrt(squared);
}

template <typename T>
auto total_deviation(const std::vector<T>& data, std::size_t n_features, const std::vector<std::size_t>& medoids)
    -> double {
    const auto n_samples = data.size() / n_features;

    auto total = 0.0;
    for (std::size_t sample = 0; sample < n_samples; ++sample) {
        auto nearest = std::numeric_limits<double>::infinity();
        for (const auto medoid : medoids) {
            nearest = std::min(nearest, distance(data, n_features, sample, medoid));
        }
        total += nearest;
    }
    return total;
}

// Coordinates drawn uniformly in [0, 10): no two candidate sets tie.
template <typename T>
auto uniform_reals(std::size_t n_samples, std::size_t n_features, std::uint32_t seed) -> std::vector<T> {
    auto engine = std::mt19937{seed};
    auto data   = std::vector<T>(n_samples * n_features);

    for (auto& value : data) {
        value = static_cast<T>(static_cast<double>(engine()) / 4294967296.0 * 10.0);
    }
    return data;
}

// The greedy BUILD, from scratch: every round tries every remaining sample and keeps the one whose medoid
// set has the lowest total deviation, the lowest index on a tie.
template <typename T>
auto brute_force_build(const std::vector<T>& data, std::size_t n_features, std::size_t n_medoids)
    -> std::vector<std::size_t> {
    const auto n_samples = data.size() / n_features;

    auto medoids = std::vector<std::size_t>{};
    for (std::size_t round = 0; round < n_medoids; ++round) {
        auto        best_total = std::numeric_limits<double>::infinity();
        std::size_t best_index = 0;

        for (std::size_t candidate = 0; candidate < n_samples; ++candidate) {
            if (std::find(medoids.begin(), medoids.end(), candidate) != medoids.end()) {
                continue;
            }
            auto trial = medoids;
            trial.push_back(candidate);

            const auto total = total_deviation(data, n_features, trial);
            if (total < best_total) {
                best_total = total;
                best_index = candidate;
            }
        }
        medoids.push_back(best_index);
    }
    return medoids;
}

template <typename T>
void expect_build_matches(std::vector<T>&    data,
                          std::size_t        n_features,
                          std::size_t        n_medoids,
                          const std::string& label) {
    const auto n_samples = data.size() / n_features;
    const auto expected  = brute_force_build(data, n_features, n_medoids);

    const auto [total_deviation_value, medoids, nearest_distances] =
        ffcl::pam::build(data.begin(), data.end(), n_features, n_medoids);

    EXPECT_EQ(medoids, expected) << label;

    // the returned deviation and distances describe the returned medoids
    EXPECT_NEAR(static_cast<double>(total_deviation_value),
                total_deviation(data, n_features, medoids),
                1e-4 * (1.0 + static_cast<double>(total_deviation_value)))
        << label;
    ASSERT_EQ(nearest_distances.size(), n_samples) << label;
    for (std::size_t index = 0; index < n_samples; ++index) {
        auto nearest = std::numeric_limits<double>::infinity();
        for (const auto medoid : medoids) {
            nearest = std::min(nearest, distance(data, n_features, index, medoid));
        }
        EXPECT_NEAR(static_cast<double>(nearest_distances[index]), nearest, 1e-5) << label << ", sample " << index;
    }

    // the precomputed matrix gives the same BUILD
    const auto matrix = ffcl::datastruct::PairwiseDistanceMatrix(data.begin(), data.end(), n_features);

    const auto [matrix_total, matrix_medoids, matrix_distances] = ffcl::pam::build(matrix, n_medoids);

    EXPECT_EQ(matrix_medoids, medoids) << label << ", from the matrix";
    EXPECT_NEAR(static_cast<double>(matrix_total),
                static_cast<double>(total_deviation_value),
                1e-4 * (1.0 + static_cast<double>(total_deviation_value)))
        << label << ", from the matrix";
    EXPECT_EQ(matrix_distances.size(), n_samples) << label << ", from the matrix";
}

TEST(PAMBuildTest, MatchesTheGreedyBruteForce) {
    for (const std::size_t n_features : {1u, 2u, 3u, 5u}) {
        auto float_data  = uniform_reals<float>(50, n_features, static_cast<std::uint32_t>(60 + n_features));
        auto double_data = uniform_reals<double>(50, n_features, static_cast<std::uint32_t>(70 + n_features));

        for (const std::size_t n_medoids : {1u, 2u, 4u, 7u}) {
            const auto label = std::to_string(n_features) + " features, " + std::to_string(n_medoids) + " medoids";

            expect_build_matches(float_data, n_features, n_medoids, "float, " + label);
            expect_build_matches(double_data, n_features, n_medoids, "double, " + label);
        }
    }
}

// Three far apart blobs: BUILD puts one medoid in each.
TEST(PAMBuildTest, PutsOneMedoidInEachSeparatedBlob) {
    auto       data       = std::vector<double>{};
    auto       blob_of    = std::vector<std::size_t>{};
    const auto n_features = std::size_t{2};

    for (std::size_t blob = 0; blob < 3; ++blob) {
        for (std::size_t sample = 0; sample < 10; ++sample) {
            data.push_back(static_cast<double>(blob) * 100.0 + static_cast<double>(sample) * 0.1);
            data.push_back(static_cast<double>(sample) * 0.1);
            blob_of.push_back(blob);
        }
    }

    const auto [total_deviation_value, medoids, nearest_distances] =
        ffcl::pam::build(data.begin(), data.end(), n_features, 3);
    static_cast<void>(total_deviation_value);
    static_cast<void>(nearest_distances);

    ASSERT_EQ(medoids.size(), 3u);
    auto blob_of_medoids = std::vector<std::size_t>{};
    for (const auto medoid : medoids) {
        blob_of_medoids.push_back(blob_of[medoid]);
    }
    std::sort(blob_of_medoids.begin(), blob_of_medoids.end());
    EXPECT_EQ(blob_of_medoids, (std::vector<std::size_t>{0, 1, 2}));
}

// As many medoids as samples: every sample, a total deviation of zero.
TEST(PAMBuildTest, AsManyMedoidsAsSamplesGivesAZeroDeviation) {
    auto data = uniform_reals<float>(6, 2, 12);

    const auto [total_deviation_value, medoids, nearest_distances] = ffcl::pam::build(data.begin(), data.end(), 2, 6);

    auto sorted = medoids;
    std::sort(sorted.begin(), sorted.end());
    EXPECT_EQ(sorted, (std::vector<std::size_t>{0, 1, 2, 3, 4, 5}));
    EXPECT_EQ(total_deviation_value, 0.0F);
    for (const auto value : nearest_distances) {
        EXPECT_EQ(value, 0.0F);
    }
}

// No medoid, or more medoids than samples, has no BUILD.
TEST(PAMBuildTest, AnImpossibleMedoidCountIsRejected) {
    auto data = uniform_reals<float>(4, 2, 5);

    EXPECT_THROW(ffcl::pam::build(data.begin(), data.end(), 2, 0), std::invalid_argument);
    EXPECT_THROW(ffcl::pam::build(data.begin(), data.end(), 2, 5), std::invalid_argument);

    const auto matrix = ffcl::datastruct::PairwiseDistanceMatrix(data.begin(), data.end(), 2);
    EXPECT_THROW(ffcl::pam::build(matrix, 0), std::invalid_argument);
    EXPECT_THROW(ffcl::pam::build(matrix, 5), std::invalid_argument);
}

}  // namespace
