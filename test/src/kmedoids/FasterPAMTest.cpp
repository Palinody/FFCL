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

// A medoid's duplicate is at distance zero from it, so the nearest-medoid tie between the two does not tell which
// one is the medoid. A medoid must never be put at a second position, whatever the duplicates, the medoid count
// and the start.
template <typename T, template <typename> class Algorithm>
void expect_distinct_medoids_on_duplicate_samples() {
    // samples 0 and 1 coincide and are both medoids at the start
    const auto pair_data = std::vector<T>{1, 4, 1, 4, 1, 0, 2, 0, 3, 0};
    for (const bool precompute : {true, false}) {
        const auto medoids = fit_from<T, Algorithm>(pair_data, 2, {1, 0, 2, 4}, precompute);
        expect_valid_medoids<T>(medoids, 4, 5, "coinciding medoids, precompute " + std::to_string(precompute));
    }
    // three levels per feature on 11 samples: every sample has duplicates
    for (const std::size_t n_features : {1, 2}) {
        for (const std::uint64_t seed : {1u, 2u, 3u}) {
            constexpr std::size_t kSamples = 11;

            const auto data = oracles::lattice_samples<T>(kSamples, n_features, seed * 7 + n_features, 3);

            for (std::size_t n_medoids = 2; n_medoids <= kSamples; ++n_medoids) {
                const auto start = initial_medoids(kSamples, n_medoids, seed * 131 + n_medoids);
                for (const bool precompute : {true, false}) {
                    const auto label = std::to_string(n_features) + " features, " + std::to_string(n_medoids) +
                                       " medoids, seed " + std::to_string(seed) + ", precompute " +
                                       std::to_string(precompute);
                    expect_valid_medoids<T>(fit_from<T, Algorithm>(data, n_features, start, precompute),
                                            n_medoids,
                                            kSamples,
                                            label);
                }
            }
        }
    }
}

TEST(FasterPAMTest, MedoidsStayDistinctOnDuplicateSamples) {
    expect_distinct_medoids_on_duplicate_samples<float, ffcl::FasterPAM>();
    expect_distinct_medoids_on_duplicate_samples<double, ffcl::FasterPAM>();
}

TEST(FasterPAMTest, FasterMSCMedoidsStayDistinctOnDuplicateSamples) {
    expect_distinct_medoids_on_duplicate_samples<float, ffcl::FasterMSC>();
    expect_distinct_medoids_on_duplicate_samples<double, ffcl::FasterMSC>();
}

// Every single swap of `medoids`, scored in double: none lowers the total deviation (FasterPAM) by more than a
// relative 1e-6, or raises the mean medoid silhouette (FasterMSC) by more than 1e-6.
template <typename T>
void expect_strict_local_optimum(const std::vector<T>&           data,
                                 std::size_t                     n_features,
                                 const std::vector<std::size_t>& medoids,
                                 bool                            silhouette,
                                 const std::string&              label) {
    const auto n_samples = data.size() / n_features;

    if (silhouette) {
        const auto current = oracles::medoid_silhouette(data, n_features, medoids);
        for (const auto& swapped : oracles::single_swaps(n_samples, medoids)) {
            ASSERT_LE(oracles::medoid_silhouette(data, n_features, swapped), current + 1e-6)
                << label << ": a swap still raises the medoid silhouette";
        }
        return;
    }
    const auto current = oracles::medoids_total_deviation(data, n_features, medoids);
    for (const auto& swapped : oracles::single_swaps(n_samples, medoids)) {
        ASSERT_GE(oracles::medoids_total_deviation(data, n_features, swapped), current * (1.0 - 1e-6))
            << label << ": a swap still lowers the total deviation";
    }
}

struct TiedStart {
    std::vector<double>      data;
    std::size_t              n_features;
    std::vector<std::size_t> start;
};

// Ties are common on small or regular data: the two samples of a two-sample cluster are equally good medoids of
// it. A tie must not be applied as an improvement. Rounding made some ties come out as tiny gains; the passes then
// swapped back and forth between the tied medoids, the restart driver saw the medoids it started the pass with and
// stopped, short of a local optimum. The starts below did that in float, double or both; the sweep covers more ties.
template <typename T, template <typename> class Algorithm>
void expect_local_optimum_on_tied_data(bool silhouette, const std::vector<TiedStart>& tied_starts) {
    for (std::size_t case_index = 0; case_index < tied_starts.size(); ++case_index) {
        const auto& [values, n_features, start] = tied_starts[case_index];

        // `values` is double; the vector is the algorithm's feature type, so the narrowing is explicit.
        auto data = std::vector<T>(values.size());
        std::transform(values.begin(), values.end(), data.begin(), [](double value) { return static_cast<T>(value); });
        for (const bool precompute : {true, false}) {
            const auto label   = "case " + std::to_string(case_index) + ", precompute " + std::to_string(precompute);
            const auto medoids = fit_from<T, Algorithm>(data, n_features, start, precompute);
            expect_valid_medoids<T>(medoids, start.size(), data.size() / n_features, label);
            expect_strict_local_optimum(data, n_features, medoids, silhouette, label);
        }
    }
    // Lattice data with few levels per feature: many equal distances. For the medoid silhouette the rows are
    // distinct: two medoids at the same coordinates make a 0 / 0 ratio, which FasterMSC counts as 0 and the oracle
    // as a silhouette of 0, so the two would not agree on what a local optimum is.
    for (std::uint64_t seed = 0; seed < 120; ++seed) {
        const std::size_t n_samples  = 5 + seed % 5;
        const std::size_t n_features = 1 + seed % 3;
        const std::size_t n_medoids  = 2 + seed % (n_samples - 2);

        const auto data =
            silhouette
                ? oracles::distinct_lattice_samples<T>(n_samples, n_features, 1000 + seed, n_features == 1 ? 12 : 4)
                : oracles::lattice_samples<T>(n_samples, n_features, 1000 + seed, 3 + seed % 3);
        const auto start = initial_medoids(n_samples, n_medoids, 2000 + seed);
        const auto label = "lattice seed " + std::to_string(seed);

        const auto medoids = fit_from<T, Algorithm>(data, n_features, start, true);
        expect_valid_medoids<T>(medoids, n_medoids, n_samples, label);
        expect_strict_local_optimum(data, n_features, medoids, silhouette, label);
    }
}

// clang-format off
const auto kPAMTiedStarts = std::vector<TiedStart>{
    {{4, 3, 0, 4, 2, 4, 2, 1}, 2, {0, 1}},
    {{3.8199080408461068, 2.0738221833846961, 4.8483956974291367, 4.6652122856248681, 1.4492072093127022,
      4.9003522221358677, 0.13026113158532007, 0.71793942343083328, 4.4616962103060276, 3.4734993571624893,
      3.6687088149649165, 0.11935027115781309, 1.7417496471197016, 2.3834987714174574, 1.1585382557543404,
      1.0090829197964251, 0.49242086227501974, 2.1970291091472993}, 2, {5, 6, 8}},
    {{1, 3, 4, 0, 2, 3, 0, 3, 4, 1, 0, 2, 2, 4, 3, 4, 3, 0}, 2, {6, 5, 2}},
    {{0, 2, 3, 4, 4, 2, 4, 0, 2, 1, 2, 2, 1, 2}, 2, {6, 1, 0, 4}},
};

const auto kMSCTiedStarts = std::vector<TiedStart>{
    {{4, 1, 4, 3, 2, 4, 1, 4, 2, 3, 3, 1, 3, 3}, 2, {3, 5, 6, 2, 1}},
    {{0, 0, 0, 3, 3, 3, 3, 0, 3, 3, 0, 0, 2, 1, 0, 3, 1, 3, 0, 3, 3, 1, 1, 0, 3, 0, 1}, 3, {1, 7, 8, 3, 0}},
    {{4, 0, 2, 0, 1, 5, 4, 0, 5, 1, 1, 1, 5, 0, 5, 4, 3, 0, 5, 1, 2}, 3, {2, 6, 3, 5, 0}},
    {{1, 2, 2, 1, 2, 1, 2, 1, 0, 2, 2, 0, 0, 0, 0, 0, 1, 2, 0, 0, 1}, 3, {3, 2, 6, 1, 4}},
};
// clang-format on

TEST(FasterPAMTest, TiesDoNotStopTheSwapsShortOfALocalOptimum) {
    expect_local_optimum_on_tied_data<float, ffcl::FasterPAM>(false, kPAMTiedStarts);
    expect_local_optimum_on_tied_data<double, ffcl::FasterPAM>(false, kPAMTiedStarts);
}

TEST(FasterPAMTest, FasterMSCTiesDoNotStopTheSwapsShortOfALocalOptimum) {
    expect_local_optimum_on_tied_data<float, ffcl::FasterMSC>(true, kMSCTiedStarts);
    expect_local_optimum_on_tied_data<double, ffcl::FasterMSC>(true, kMSCTiedStarts);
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
