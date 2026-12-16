// Lloyd and Hamerly against a brute-force Lloyd in double precision.
//
// From the same initial centroids, Lloyd's iteration is deterministic and Hamerly's is an exact acceleration of
// it: both must converge to the centroids of the brute force, with the same assignment, centroid for centroid
// (the centroids keep the order of the initial ones). The data are generic real values, so no sample is ever at
// the same distance from two centroids.

#include <gtest/gtest.h>

#include "ffcl/common/Views.hpp"
#include "ffcl/kmeans/Hamerly.hpp"
#include "ffcl/kmeans/KMeans.hpp"
#include "ffcl/kmeans/Lloyd.hpp"

#include "base_fixtures/Oracles.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

namespace {

namespace oracles = ffcl::oracles;

// `n_centroids` distinct samples drawn from a fixed seed, as initial centroids.
template <typename T>
auto initial_centroids(const std::vector<T>& data, std::size_t n_features, std::size_t n_centroids, std::uint64_t seed)
    -> std::vector<T> {
    auto generator = oracles::SplitMix64(seed);
    auto chosen    = std::vector<std::size_t>{};
    while (chosen.size() < n_centroids) {
        const auto candidate = static_cast<std::size_t>(generator.below(data.size() / n_features));
        if (std::ranges::find(chosen, candidate) == chosen.end()) {
            chosen.push_back(candidate);
        }
    }
    auto centroids = std::vector<T>{};
    for (const auto index : chosen) {
        centroids.insert(centroids.end(),
                         data.begin() + static_cast<std::ptrdiff_t>(index * n_features),
                         data.begin() + static_cast<std::ptrdiff_t>((index + 1) * n_features));
    }
    return centroids;
}

template <typename T, template <typename> class Algorithm>
auto fit(const std::vector<T>& data, std::size_t n_features, const std::vector<T>& start, std::size_t max_iter) {
    const auto samples = ffcl::make_samples_view(data, n_features);

    auto kmeans = ffcl::KMeans<T>(start.size() / n_features, start);
    kmeans.set_options(typename ffcl::KMeans<T>::Options().max_iter(max_iter));
    const auto centroids = kmeans.template fit<Algorithm>(samples);
    return std::pair{centroids, kmeans.predict(samples)};
}

template <typename T>
void expect_lloyd_and_hamerly_match_the_oracle(std::size_t n_features) {
    const auto data = oracles::blobs<T>({std::vector<double>(n_features, 0.0),
                                         std::vector<double>(n_features, 1.0),
                                         std::vector<double>(n_features, 2.0),
                                         std::vector<double>(n_features, 3.0)},
                                        40,
                                        2.0,
                                        700 + n_features);

    for (const std::size_t n_centroids : {1, 2, 3, 6}) {
        for (const std::uint64_t seed : {5u, 6u}) {
            const auto label = std::to_string(n_features) + " features, " + std::to_string(n_centroids) +
                               " centroids, seed " + std::to_string(seed);
            const auto start = initial_centroids(data, n_features, n_centroids, seed);

            auto oracle_start                                    = std::vector<double>(start.begin(), start.end());
            const auto [expected_centroids, expected_assignment] = oracles::lloyd(data, n_features, oracle_start, 1000);

            const auto [lloyd_centroids, lloyd_labels]     = fit<T, ffcl::Lloyd>(data, n_features, start, 1000);
            const auto [hamerly_centroids, hamerly_labels] = fit<T, ffcl::Hamerly>(data, n_features, start, 1000);

            EXPECT_EQ(lloyd_labels, expected_assignment) << "Lloyd, " << label;
            EXPECT_EQ(hamerly_labels, expected_assignment) << "Hamerly, " << label;
            ASSERT_EQ(lloyd_centroids.size(), expected_centroids.size()) << label;
            ASSERT_EQ(hamerly_centroids.size(), expected_centroids.size()) << label;
            for (std::size_t position = 0; position < expected_centroids.size(); ++position) {
                EXPECT_NEAR(static_cast<double>(lloyd_centroids[position]), expected_centroids[position], 1e-4)
                    << "Lloyd, " << label;
                EXPECT_NEAR(static_cast<double>(hamerly_centroids[position]), expected_centroids[position], 1e-4)
                    << "Hamerly, " << label;
            }
        }
    }
}

TEST(LloydTest, FloatLloydAndHamerlyConvergeToTheBruteForce) {
    for (const std::size_t n_features : {1, 2, 3, 5, 18}) {
        expect_lloyd_and_hamerly_match_the_oracle<float>(n_features);
    }
}

TEST(LloydTest, DoubleLloydAndHamerlyConvergeToTheBruteForce) {
    for (const std::size_t n_features : {1, 2, 4, 7}) {
        expect_lloyd_and_hamerly_match_the_oracle<double>(n_features);
    }
}

// One iteration is one centroid update from the initial assignment: max_iter really bounds the iterations, and
// Lloyd and Hamerly agree after every number of them.
TEST(LloydTest, MaxIterBoundsTheIterations) {
    constexpr std::size_t kFeatures = 2;

    const auto data  = oracles::blobs<double>({{0.0, 0.0}, {1.0, 0.5}, {2.0, 2.0}}, 30, 2.5, 11);
    const auto start = initial_centroids(data, kFeatures, 3, 2);

    for (const std::size_t max_iter : {1, 2, 3, 5}) {
        const auto [expected, assignment] =
            oracles::lloyd(data, kFeatures, std::vector<double>(start.begin(), start.end()), max_iter);
        (void)assignment;

        const auto [lloyd, lloyd_labels]     = fit<double, ffcl::Lloyd>(data, kFeatures, start, max_iter);
        const auto [hamerly, hamerly_labels] = fit<double, ffcl::Hamerly>(data, kFeatures, start, max_iter);

        ASSERT_EQ(lloyd.size(), expected.size());
        for (std::size_t position = 0; position < expected.size(); ++position) {
            EXPECT_NEAR(lloyd[position], expected[position], 1e-9) << "Lloyd, max_iter " << max_iter;
            EXPECT_NEAR(hamerly[position], expected[position], 1e-9) << "Hamerly, max_iter " << max_iter;
        }
        EXPECT_EQ(lloyd_labels, hamerly_labels) << "max_iter " << max_iter;
    }
}

// The loss a restart is ranked on is the loss of the centroids it returns: the sum of the distances from every
// sample to its nearest centroid. Hamerly summed the distances to the centroids the samples were assigned to before
// the last update, so a restart stopped by max_iter was ranked on a stale quantity, unlike Lloyd's.
TEST(LloydTest, TotalDeviationIsTheLossOfTheCurrentCentroids) {
    constexpr std::size_t kFeatures = 2;

    const auto data    = oracles::blobs<double>({{0.0, 0.0}, {1.0, 0.5}, {2.0, 2.0}}, 30, 2.5, 11);
    const auto samples = ffcl::make_samples_view(data, kFeatures);

    const auto loss_of = [&](const std::vector<double>& centroids) {
        auto loss = 0.0;
        for (std::size_t index = 0; index < data.size() / kFeatures; ++index) {
            auto nearest = std::numeric_limits<double>::infinity();
            for (std::size_t centroid = 0; centroid < centroids.size() / kFeatures; ++centroid) {
                nearest = std::min(nearest,
                                   std::hypot(data[index * kFeatures] - centroids[centroid * kFeatures],
                                              data[index * kFeatures + 1] - centroids[centroid * kFeatures + 1]));
            }
            loss += nearest;
        }
        return loss;
    };

    for (const std::uint64_t seed : {2u, 3u, 4u}) {
        const auto start = initial_centroids(data, kFeatures, 3, seed);

        auto lloyd   = ffcl::Lloyd<decltype(samples)>(samples, start);
        auto hamerly = ffcl::Hamerly<decltype(samples)>(samples, start);

        for (std::size_t n_steps = 0; n_steps <= 3; ++n_steps) {
            const auto label = "seed " + std::to_string(seed) + ", " + std::to_string(n_steps) + " steps";
            if (n_steps > 0) {
                lloyd.step();
                hamerly.step();
            }
            EXPECT_NEAR(lloyd.total_deviation(), loss_of(lloyd.centroids()), 1e-9) << "Lloyd, " << label;
            EXPECT_NEAR(hamerly.total_deviation(), loss_of(hamerly.centroids()), 1e-9) << "Hamerly, " << label;
        }
    }
}

// The fully static and the static-feature views run other kernels and give the same centroids.
TEST(LloydTest, StaticExtentsGiveTheSameCentroids) {
    constexpr std::size_t kSamples  = 90;
    constexpr std::size_t kFeatures = 3;

    const auto data  = oracles::blobs<float>({{0.0, 0.0, 0.0}, {3.0, 3.0, 3.0}, {0.0, 3.0, 0.0}}, 30, 2.0, 13);
    const auto start = initial_centroids(data, kFeatures, 3, 1);

    const auto [expected, assignment] =
        oracles::lloyd(data, kFeatures, std::vector<double>(start.begin(), start.end()), 1000);

    const auto check = [&](const auto& samples, const char* label) {
        for (const bool hamerly : {false, true}) {
            auto kmeans    = ffcl::KMeans<float>(3, start);
            auto centroids = hamerly ? kmeans.fit<ffcl::Hamerly>(samples) : kmeans.fit<ffcl::Lloyd>(samples);
            ASSERT_EQ(centroids.size(), expected.size()) << label;
            for (std::size_t position = 0; position < expected.size(); ++position) {
                EXPECT_NEAR(static_cast<double>(centroids[position]), expected[position], 1e-4) << label;
            }
            EXPECT_EQ(kmeans.predict(samples), assignment) << label;
        }
    };
    check(ffcl::make_samples_view<kFeatures>(data), "static features");
    check(ffcl::make_samples_view<kSamples, kFeatures>(data), "fully static");
}

// `forward` is the distance from every sample to its nearest centroid and `predict` that centroid's position.
TEST(LloydTest, ForwardAndPredictAreTheNearestCentroid) {
    constexpr std::size_t kFeatures = 4;

    const auto data      = oracles::uniform_reals<float>(70, kFeatures, 21);
    const auto samples   = ffcl::make_samples_view(data, kFeatures);
    const auto centroids = std::vector<float>{0.1f, 0.2f, 0.3f, 0.4f, 0.9f, 0.8f, 0.7f, 0.6f, 0.5f, 0.5f, 0.1f, 0.9f};

    // the queries run on the fitted centroids, which the oracle reads back
    auto       kmeans = ffcl::KMeans<float>(3, centroids);
    const auto fitted = kmeans.fit<ffcl::Lloyd>(samples);

    const auto distances = kmeans.forward(samples);
    const auto labels    = kmeans.predict(samples);
    ASSERT_EQ(distances.size(), 70u);
    ASSERT_EQ(labels.size(), 70u);
    for (std::size_t index = 0; index < 70; ++index) {
        auto        nearest  = std::numeric_limits<double>::infinity();
        std::size_t position = 0;
        for (std::size_t centroid = 0; centroid < 3; ++centroid) {
            auto sum = 0.0;
            for (std::size_t feature = 0; feature < kFeatures; ++feature) {
                const auto difference = static_cast<double>(data[index * kFeatures + feature]) -
                                        static_cast<double>(fitted[centroid * kFeatures + feature]);
                sum += difference * difference;
            }
            if (sum < nearest) {
                nearest  = sum;
                position = centroid;
            }
        }
        EXPECT_NEAR(static_cast<double>(distances[index]), std::sqrt(nearest), 1e-5) << "sample " << index;
        EXPECT_EQ(labels[index], position) << "sample " << index;
    }
}

// Small integer coordinates make exact distance ties common, and keep every cluster sum exact, so Lloyd and Hamerly
// see bit-identical centroids. A sample as near to two centroids goes to the lower index in both: Hamerly used to
// keep its current centroid on a tie (and compared square roots, which turns nearly equal squared distances into
// ties), and then converged elsewhere.
TEST(LloydTest, HamerlyBreaksTiesLikeLloyd) {
    auto generator = oracles::SplitMix64(2026);
    for (std::size_t trial = 0; trial < 500; ++trial) {
        const auto n_features  = static_cast<std::size_t>(1 + generator.below(2));
        const auto n_samples   = static_cast<std::size_t>(6 + generator.below(10));
        const auto n_centroids = static_cast<std::size_t>(2 + generator.below(3));

        auto data = std::vector<double>(n_samples * n_features);
        for (auto& value : data) {
            value = static_cast<double>(generator.below(9));
        }
        // the first samples, shifted by 0, 0.5 or 1: distinct starts that are often equidistant from samples
        auto start = std::vector<double>(n_centroids * n_features);
        for (std::size_t index = 0; index < start.size(); ++index) {
            start[index] = data[index] + 0.5 * static_cast<double>(generator.below(3));
        }
        const auto samples = ffcl::make_samples_view(data, n_features);

        auto lloyd   = ffcl::KMeans<double>(n_centroids, start, ffcl::KMeans<double>::Options().max_iter(50));
        auto hamerly = ffcl::KMeans<double>(n_centroids, start, ffcl::KMeans<double>::Options().max_iter(50));
        EXPECT_EQ(lloyd.fit<ffcl::Lloyd>(samples), hamerly.fit<ffcl::Hamerly>(samples)) << "trial " << trial;
        EXPECT_EQ(lloyd.predict(samples), hamerly.predict(samples)) << "trial " << trial;
    }
}

}  // namespace
