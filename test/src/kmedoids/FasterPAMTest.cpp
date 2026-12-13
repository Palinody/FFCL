// FasterPAM and FasterMSC against their definitions.
//
// Both are swap-based local searches: they stop when no swap of one medoid with one non-medoid improves the
// objective (the total deviation for FasterPAM, the medoid silhouette for FasterMSC). The oracle checks exactly
// that, by trying every single swap of the returned medoids, so the test does not depend on which local optimum
// a start leads to. The starts are fixed (no random draw), the data are generic real values (no distance ties).
//
// The same fit must come out of the samples with and without the precomputed matrix and from a caller's
// precomputed matrix, and `forward` and `predict` must be the nearest medoid of every sample.

#include <gtest/gtest.h>

#include "ffcl/common/Views.hpp"
#include "ffcl/datastruct/matrix/PairwiseDistanceMatrix.hpp"
#include "ffcl/kmedoids/FasterMSC.hpp"
#include "ffcl/kmedoids/FasterPAM.hpp"
#include "ffcl/kmedoids/KMedoids.hpp"

#include "base_fixtures/Oracles.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <set>
#include <string>
#include <vector>

namespace {

namespace oracles = ffcl::oracles;

// `n_medoids` distinct sample indices drawn from a fixed seed.
auto initial_medoids(std::size_t n_samples, std::size_t n_medoids, std::uint64_t seed) -> std::vector<std::size_t> {
    auto generator = oracles::SplitMix64(seed);
    auto chosen    = std::vector<std::size_t>{};
    while (chosen.size() < n_medoids) {
        const auto candidate = static_cast<std::size_t>(generator.below(n_samples));
        if (std::ranges::find(chosen, candidate) == chosen.end()) {
            chosen.push_back(candidate);
        }
    }
    return chosen;
}

template <typename T>
void expect_valid_medoids(const std::vector<std::size_t>& medoids,
                          std::size_t                     n_medoids,
                          std::size_t                     n_samples,
                          const std::string&              label) {
    ASSERT_EQ(medoids.size(), n_medoids) << label;
    for (const auto medoid : medoids) {
        ASSERT_LT(medoid, n_samples) << label;
    }
    ASSERT_EQ(std::set<std::size_t>(medoids.begin(), medoids.end()).size(), n_medoids)
        << label << ": a sample is a medoid twice";
}

// No single swap lowers the total deviation by more than the rounding of the float sums.
template <typename T>
void expect_total_deviation_local_optimum(const std::vector<T>&           data,
                                          std::size_t                     n_features,
                                          const std::vector<std::size_t>& medoids,
                                          const std::string&              label) {
    const auto n_samples = data.size() / n_features;
    const auto current   = oracles::medoids_total_deviation(data, n_features, medoids);
    const auto tolerance = 1e-5 * current;

    for (const auto& swapped : oracles::single_swaps(n_samples, medoids)) {
        const auto value = oracles::medoids_total_deviation(data, n_features, swapped);
        ASSERT_GE(value, current - tolerance)
            << label << ": a swap still lowers the total deviation from " << current << " to " << value;
    }
}

// No single swap raises the medoid silhouette by more than the rounding of the float sums.
template <typename T>
void expect_medoid_silhouette_local_optimum(const std::vector<T>&           data,
                                            std::size_t                     n_features,
                                            const std::vector<std::size_t>& medoids,
                                            const std::string&              label) {
    const auto n_samples = data.size() / n_features;
    const auto current   = oracles::medoid_silhouette(data, n_features, medoids);

    for (const auto& swapped : oracles::single_swaps(n_samples, medoids)) {
        const auto value = oracles::medoid_silhouette(data, n_features, swapped);
        ASSERT_LE(value, current + 1e-5) << label << ": a swap still raises the medoid silhouette from " << current
                                         << " to " << value;
    }
}

template <typename T>
void expect_forward_and_predict_match(const std::vector<T>&           data,
                                      std::size_t                     n_features,
                                      const ffcl::KMedoids<T>&        kmedoids,
                                      const std::vector<std::size_t>& medoids,
                                      const std::string&              label) {
    const auto n_samples = data.size() / n_features;
    const auto samples   = ffcl::make_samples_view(data, n_features);

    const auto distances = kmedoids.forward(samples);
    const auto labels    = kmedoids.predict(samples);

    const auto matrix = ffcl::datastruct::PairwiseDistanceMatrix<decltype(samples)>(samples);
    EXPECT_EQ(kmedoids.predict(matrix), labels) << label << ": predict(matrix) differs from predict(samples)";
    const auto matrix_distances = kmedoids.forward(matrix);

    ASSERT_EQ(distances.size(), n_samples) << label;
    ASSERT_EQ(labels.size(), n_samples) << label;
    ASSERT_EQ(matrix_distances.size(), n_samples) << label;

    for (std::size_t index = 0; index < n_samples; ++index) {
        auto        nearest          = std::numeric_limits<double>::infinity();
        std::size_t nearest_position = 0;
        for (std::size_t position = 0; position < medoids.size(); ++position) {
            const auto value = oracles::distance(data, n_features, index, medoids[position]);
            if (value < nearest) {
                nearest          = value;
                nearest_position = position;
            }
        }
        EXPECT_NEAR(static_cast<double>(distances[index]), nearest, 1e-5) << label << " sample " << index;
        EXPECT_NEAR(static_cast<double>(matrix_distances[index]), nearest, 1e-5) << label << " sample " << index;
        EXPECT_EQ(labels[index], nearest_position) << label << " sample " << index;
    }
}

template <typename T, template <typename> class Algorithm>
auto fit_from(const std::vector<T>&           data,
              std::size_t                     n_features,
              const std::vector<std::size_t>& start,
              bool                            precompute) -> std::vector<std::size_t> {
    const auto samples = ffcl::make_samples_view(data, n_features);
    if (precompute) {
        auto kmedoids = ffcl::KMedoids<T, true>(start.size(), start);
        return kmedoids.template fit<Algorithm>(samples);
    }
    auto kmedoids = ffcl::KMedoids<T, false>(start.size(), start);
    return kmedoids.template fit<Algorithm>(samples);
}

template <typename T, template <typename> class Algorithm>
void expect_algorithm_matches_its_definition(bool silhouette) {
    constexpr std::size_t kSamples = 70;

    for (const std::size_t n_features : {1, 2, 3, 6}) {
        // four loose blobs, so there are several local optima to fall into
        const auto data      = oracles::blobs<T>({std::vector<double>(n_features, 0.0),
                                                  std::vector<double>(n_features, 1.0),
                                                  std::vector<double>(n_features, 2.5),
                                                  std::vector<double>(n_features, 4.0)},
                                                 kSamples / 4,
                                                 1.5,
                                                 500 + n_features);
        const auto n_samples = data.size() / n_features;
        const auto samples   = ffcl::make_samples_view(data, n_features);

        for (const std::size_t n_medoids : {2, 3, 5}) {
            for (const std::uint64_t seed : {1u, 2u}) {
                const auto start = initial_medoids(n_samples, n_medoids, seed * 31 + n_medoids);
                const auto label = std::to_string(n_features) + " features, " + std::to_string(n_medoids) +
                                   " medoids, start seed " + std::to_string(seed);

                auto       kmedoids = ffcl::KMedoids<T>(n_medoids, start);
                const auto medoids  = kmedoids.template fit<Algorithm>(samples);

                expect_valid_medoids<T>(medoids, n_medoids, n_samples, label);
                if (silhouette) {
                    expect_medoid_silhouette_local_optimum(data, n_features, medoids, label);
                } else {
                    expect_total_deviation_local_optimum(data, n_features, medoids, label);
                }
                expect_forward_and_predict_match(data, n_features, kmedoids, medoids, label);

                // the same swaps without the precomputed matrix, and from the caller's matrix
                EXPECT_EQ((fit_from<T, Algorithm>(data, n_features, start, false)), medoids)
                    << label << ": without the precomputed matrix";

                const auto matrix      = ffcl::datastruct::PairwiseDistanceMatrix<decltype(samples)>(samples);
                auto       from_matrix = ffcl::KMedoids<T>(n_medoids, start);
                EXPECT_EQ(from_matrix.template fit<Algorithm>(matrix), medoids) << label << ": from a caller's matrix";
            }
        }
    }
}

TEST(FasterPAMTest, FloatResultIsASwapLocalOptimumOfTheTotalDeviation) {
    expect_algorithm_matches_its_definition<float, ffcl::FasterPAM>(false);
}

TEST(FasterPAMTest, DoubleResultIsASwapLocalOptimumOfTheTotalDeviation) {
    expect_algorithm_matches_its_definition<double, ffcl::FasterPAM>(false);
}

TEST(FasterPAMTest, FasterMSCFloatResultIsASwapLocalOptimumOfTheMedoidSilhouette) {
    expect_algorithm_matches_its_definition<float, ffcl::FasterMSC>(true);
}

TEST(FasterPAMTest, FasterMSCDoubleResultIsASwapLocalOptimumOfTheMedoidSilhouette) {
    expect_algorithm_matches_its_definition<double, ffcl::FasterMSC>(true);
}

// With one medoid every sample is one swap away from every other choice, so the swap-local optimum is the
// global one: the sample of least total distance to the others.
TEST(FasterPAMTest, OneMedoidIsTheSampleOfLeastTotalDistance) {
    const auto data      = oracles::uniform_reals<double>(60, 3, 8);
    const auto n_samples = data.size() / 3;

    std::size_t best       = 0;
    auto        best_total = std::numeric_limits<double>::infinity();
    for (std::size_t candidate = 0; candidate < n_samples; ++candidate) {
        const auto total = oracles::medoids_total_deviation(data, 3, {candidate});
        if (total < best_total) {
            best_total = total;
            best       = candidate;
        }
    }
    for (const std::size_t start : {std::size_t{0}, std::size_t{17}, std::size_t{59}}) {
        auto kmedoids = ffcl::KMedoids<double>(1, std::vector<std::size_t>{start});
        EXPECT_EQ(kmedoids.fit<ffcl::FasterPAM>(ffcl::make_samples_view(data, 3)), std::vector<std::size_t>{best})
            << "start " << start;
    }
}

// As many medoids as samples: every sample is a medoid, at distance 0 from itself, whatever the random draw.
TEST(FasterPAMTest, AsManyMedoidsAsSamplesMakesEverySampleAMedoid) {
    const auto data    = oracles::uniform_reals<float>(9, 2, 4);
    const auto samples = ffcl::make_samples_view(data, 2);

    for (const bool silhouette : {false, true}) {
        auto       kmedoids = ffcl::KMedoids<float>(9);
        const auto medoids =
            silhouette ? kmedoids.fit<ffcl::FasterMSC>(samples) : kmedoids.fit<ffcl::FasterPAM>(samples);
        expect_valid_medoids<float>(medoids, 9, 9, silhouette ? "FasterMSC" : "FasterPAM");

        const auto distances = kmedoids.forward(samples);
        const auto labels    = kmedoids.predict(samples);
        for (std::size_t index = 0; index < 9; ++index) {
            EXPECT_EQ(distances[index], 0.0f);
            EXPECT_EQ(medoids[labels[index]], index);
        }
    }
}

// A random start (the default) still ends in a swap-local optimum, whatever the draw, and n_init restarts keep
// the best of theirs: never worse than what the first restart alone would give is not checkable without the
// seed, but the result is a local optimum either way.
TEST(FasterPAMTest, RandomStartsEndInALocalOptimum) {
    const auto data    = oracles::blobs<double>({{0.0, 0.0}, {3.0, 0.0}, {0.0, 3.0}}, 15, 1.0, 9);
    const auto samples = ffcl::make_samples_view(data, 2);

    for (const std::size_t n_init : {1, 4}) {
        auto       kmedoids = ffcl::KMedoids<double>(3, ffcl::KMedoids<double>::Options().n_init(n_init));
        const auto medoids  = kmedoids.fit(samples);
        expect_valid_medoids<double>(medoids, 3, 45, "n_init " + std::to_string(n_init));
        expect_total_deviation_local_optimum(data, 2, medoids, "n_init " + std::to_string(n_init));
    }
}

// max_iter bounds the swap passes: one pass from a bad start is not yet a local optimum, and turning early
// stopping off past the convergence changes nothing (the optimum is a fixed point of a pass).
TEST(FasterPAMTest, MaxIterAndEarlyStoppingChangeTheNumberOfPasses) {
    const auto data      = oracles::blobs<double>({{0.0, 0.0}, {6.0, 0.0}, {0.0, 6.0}, {6.0, 6.0}}, 20, 1.0, 10);
    const auto samples   = ffcl::make_samples_view(data, 2);
    const auto n_samples = data.size() / 2;
    // every medoid starts in the first blob
    const auto start = std::vector<std::size_t>{0, 1, 2, 3};

    using Options = ffcl::KMedoids<double>::Options;

    auto       converged         = ffcl::KMedoids<double>(4, start, Options().max_iter(100));
    const auto converged_medoids = converged.fit(samples);
    expect_total_deviation_local_optimum(data, 2, converged_medoids, "converged");

    auto never_stopping = ffcl::KMedoids<double>(4, start, Options().max_iter(30).early_stopping(false));
    EXPECT_EQ(never_stopping.fit(samples), converged_medoids);

    auto with_patience = ffcl::KMedoids<double>(4, start, Options().max_iter(100).patience(3));
    EXPECT_EQ(with_patience.fit(samples), converged_medoids);

    // a single pass already swaps, so the medoids moved, but the total deviation is not lower than the converged
    auto one_pass = ffcl::KMedoids<double>(4, start);
    one_pass.set_options(Options().max_iter(1));
    const auto one_pass_medoids = one_pass.fit(samples);
    expect_valid_medoids<double>(one_pass_medoids, 4, n_samples, "max_iter 1");
    EXPECT_NE(one_pass_medoids, start);
    EXPECT_GE(oracles::medoids_total_deviation(data, 2, one_pass_medoids),
              oracles::medoids_total_deviation(data, 2, converged_medoids) - 1e-9);
}

}  // namespace
