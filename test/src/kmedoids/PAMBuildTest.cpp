// PAM's BUILD initialisation against a brute-force greedy oracle.

#include <gtest/gtest.h>

#include "ffcl/datastruct/matrix/PairwiseDistanceMatrix.hpp"
#include "ffcl/kmedoids/PAMBuild.hpp"

#include "base_fixtures/ClusteringFixtures.hpp"

#include <algorithm>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <vector>

namespace {

using dType = float;

namespace Fixture = ffcl::fixtures;

// The greedy BUILD: the first medoid minimises the total distance, every next one minimises the total deviation
// after it is added. Ties keep the lowest index.
auto brute_force_build(const std::vector<dType>& data, std::size_t n_features, std::size_t n_medoids)
    -> std::vector<std::size_t> {
    const auto n_samples = data.size() / n_features;

    const auto distance = [&](std::size_t left, std::size_t right) {
        return Fixture::reference_euclidean_distance(data.data() + left * n_features,
                                                     data.data() + right * n_features,
                                                     n_features);
    };

    auto medoids = std::vector<std::size_t>{};
    auto nearest = std::vector<double>(n_samples, std::numeric_limits<double>::infinity());

    for (std::size_t medoid_index = 0; medoid_index < n_medoids; ++medoid_index) {
        auto best_index = std::size_t{0};
        auto best_total = std::numeric_limits<double>::infinity();

        for (std::size_t candidate = 0; candidate < n_samples; ++candidate) {
            if (std::ranges::find(medoids, candidate) != medoids.end()) {
                continue;
            }
            auto total = 0.0;
            for (std::size_t sample = 0; sample < n_samples; ++sample) {
                if (std::ranges::find(medoids, sample) != medoids.end()) {
                    continue;
                }
                total += std::min(nearest[sample], static_cast<double>(distance(candidate, sample)));
            }
            if (total < best_total) {
                best_total = total;
                best_index = candidate;
            }
        }
        medoids.push_back(best_index);
        for (std::size_t sample = 0; sample < n_samples; ++sample) {
            nearest[sample] = std::min(nearest[sample], static_cast<double>(distance(best_index, sample)));
        }
    }
    return medoids;
}

TEST(PAMBuildTest, MatchesTheGreedyBruteForce) {
    auto&      data       = Fixture::two_blobs();
    const auto n_features = std::size_t{2};
    const auto samples    = ffcl::make_samples_view(data, n_features);

    for (std::size_t n_medoids = 1; n_medoids <= 4; ++n_medoids) {
        const auto expected                              = brute_force_build(data, n_features, n_medoids);
        const auto [total_deviation, medoids, distances] = ffcl::pam::build(samples, n_medoids);

        EXPECT_EQ(medoids, expected) << "n_medoids " << n_medoids;
        EXPECT_EQ(distances.size(), data.size() / n_features);

        // the returned total deviation is the sum of the returned nearest distances
        auto recomputed = 0.0;
        for (const auto nearest_distance : distances) {
            recomputed += static_cast<double>(nearest_distance);
        }
        EXPECT_NEAR(static_cast<double>(total_deviation), recomputed, 1e-4);
    }
}

TEST(PAMBuildTest, MatrixOverloadMatchesTheSamplesOverload) {
    auto&      data       = Fixture::two_blobs();
    const auto n_features = std::size_t{2};
    const auto samples    = ffcl::make_samples_view(data, n_features);
    const auto matrix     = ffcl::datastruct::PairwiseDistanceMatrix(samples);

    const auto [from_samples_total, from_samples_medoids, from_samples_distances] = ffcl::pam::build(samples, 3);
    const auto [from_matrix_total, from_matrix_medoids, from_matrix_distances]    = ffcl::pam::build(matrix, 3);

    EXPECT_EQ(from_samples_medoids, from_matrix_medoids);
    EXPECT_FLOAT_EQ(from_samples_total, from_matrix_total);
    EXPECT_EQ(from_samples_distances, from_matrix_distances);
}

TEST(PAMBuildTest, RejectsAnImpossibleMedoidCount) {
    auto&      data       = Fixture::two_blobs();
    const auto n_features = std::size_t{2};
    const auto samples    = ffcl::make_samples_view(data, n_features);

    EXPECT_THROW(ffcl::pam::build(samples, 0), std::invalid_argument);
    EXPECT_THROW(ffcl::pam::build(samples, data.size() / n_features + 1), std::invalid_argument);
}

}  // namespace

int main(int argc, char** argv) {
    testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
