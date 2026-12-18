#include <gtest/gtest.h>

#include "ffcl/kmedoids/KMedoids.hpp"

#include "base_fixtures/ClusteringFixtures.hpp"
#include "base_fixtures/OracleFixtures.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

#if defined(_OPENMP) && defined(THREADS_ENABLED) && THREADS_ENABLED
#include <omp.h>
#include <random>
#endif

namespace {

using dType = float;

namespace Fixture = ffcl::fixtures;

// The best medoid of each square is the corner closest to the centre, and the two medoids must not
// come from the same square.
TEST(KMedoidsTest, SelectsOneMedoidPerSquare) {
    auto&      data       = Fixture::two_blobs();
    const auto n_features = std::size_t{2};

    auto kmedoids = ffcl::KMedoids<dType>(2);

    const auto medoid_indices = kmedoids.fit(data.begin(), data.end(), n_features);

    ASSERT_EQ(medoid_indices.size(), 2u);

    const bool first_in_square_0  = medoid_indices[0] < 4;
    const bool second_in_square_0 = medoid_indices[1] < 4;

    EXPECT_NE(first_in_square_0, second_in_square_0)
        << "medoids " << medoid_indices[0] << " and " << medoid_indices[1] << " both come from the same square";
}

TEST(KMedoidsTest, PredictAssignsEachSquareToOneCluster) {
    auto&      data       = Fixture::two_blobs();
    const auto n_features = std::size_t{2};

    auto kmedoids = ffcl::KMedoids<dType>(2);
    kmedoids.fit(data.begin(), data.end(), n_features);

    const auto predictions = kmedoids.predict(data.begin(), data.end(), n_features);

    ASSERT_EQ(predictions.size(), 8u);
    EXPECT_EQ(Fixture::count_clusters(predictions, static_cast<std::size_t>(-1)), 2u);

    EXPECT_EQ(predictions[0], predictions[1]);
    EXPECT_EQ(predictions[4], predictions[5]);
    EXPECT_NE(predictions[0], predictions[4]);
}

// FasterPAM and FasterMSC must put one medoid in each square from *every* pair of starting samples, with
// and without the precomputed distance matrix. This replaces a test that tried 40 random starts and only
// asked that one of them succeed, which hid the medoid-index and two-medoid bugs.
template <template <typename> class Algorithm, bool PrecomputePairwiseDistanceMatrix>
void expect_one_medoid_per_square_from_every_start() {
    auto&      data       = Fixture::two_blobs();
    const auto n_features = std::size_t{2};
    const auto n_samples  = data.size() / n_features;

    for (std::size_t first = 0; first < n_samples; ++first) {
        for (std::size_t second = first + 1; second < n_samples; ++second) {
            auto kmedoids =
                ffcl::KMedoids<dType, PrecomputePairwiseDistanceMatrix>(2, std::vector<std::size_t>{first, second});

            const auto indices = kmedoids.template fit<Algorithm>(data.begin(), data.end(), n_features);

            ASSERT_EQ(indices.size(), 2u);
            EXPECT_NE(indices[0] < 4, indices[1] < 4)
                << "start " << first << "," << second << " left both medoids in one square: " << indices[0] << " and "
                << indices[1];
        }
    }
}

TEST(KMedoidsTest, FasterPAMReachesBothSquaresFromEveryStart) {
    expect_one_medoid_per_square_from_every_start<ffcl::FasterPAM, true>();
    expect_one_medoid_per_square_from_every_start<ffcl::FasterPAM, false>();
}

TEST(KMedoidsTest, FasterMSCReachesBothSquaresFromEveryStart) {
    expect_one_medoid_per_square_from_every_start<ffcl::FasterMSC, true>();
    expect_one_medoid_per_square_from_every_start<ffcl::FasterMSC, false>();
}

// The default random start stays covered: it is deterministic now, because every possible start converges.
TEST(KMedoidsTest, DefaultRandomStartSplitsTheSquares) {
    auto&      data       = Fixture::two_blobs();
    const auto n_features = std::size_t{2};

    for (const auto algorithm : {0, 1}) {
        auto       kmedoids = ffcl::KMedoids<dType>(2);
        const auto indices  = algorithm == 0 ? kmedoids.fit<ffcl::FasterPAM>(data.begin(), data.end(), n_features)
                                             : kmedoids.fit<ffcl::FasterMSC>(data.begin(), data.end(), n_features);

        ASSERT_EQ(indices.size(), 2u);
        EXPECT_NE(indices[0] < 4, indices[1] < 4) << "algorithm " << algorithm;
    }
}

// The speculative eager swap loop evaluates a batch of candidates in parallel and then applies the first
// accepted one in index order, so it must reproduce the sequential loop exactly. A fixed initialisation
// removes the random start from the comparison.
template <template <typename> class Algorithm>
void expect_same_medoids_for_any_thread_count(const std::vector<dType>& data, std::size_t n_features, std::size_t k) {
    auto initial_medoids = std::vector<std::size_t>{};
    for (std::size_t medoid_index = 0; medoid_index < k; ++medoid_index) {
        initial_medoids.push_back(medoid_index);
    }
    const auto fit_with_threads = [&](int n_threads) {
        auto kmedoids = ffcl::KMedoids<dType>(k, initial_medoids);
        kmedoids.set_options(typename ffcl::KMedoids<dType>::Options().max_iter(100));

#if defined(_OPENMP) && defined(THREADS_ENABLED) && THREADS_ENABLED
        const auto previous_threads = omp_get_max_threads();
        omp_set_num_threads(n_threads);
#else
        ffcl::common::ignore_parameters(n_threads);
#endif
        const auto medoids = kmedoids.fit<Algorithm>(data.begin(), data.end(), n_features);
#if defined(_OPENMP) && defined(THREADS_ENABLED) && THREADS_ENABLED
        omp_set_num_threads(previous_threads);
#endif
        return medoids;
    };

    EXPECT_EQ(fit_with_threads(1), fit_with_threads(4));
}

TEST(KMedoidsTest, FasterPAMDoesNotDependOnTheThreadCount) {
    auto&      data       = Fixture::two_blobs();
    const auto n_features = std::size_t{2};

    expect_same_medoids_for_any_thread_count<ffcl::FasterPAM>(data, n_features, 2);
    expect_same_medoids_for_any_thread_count<ffcl::FasterPAM>(data, n_features, 3);
}

TEST(KMedoidsTest, FasterMSCDoesNotDependOnTheThreadCount) {
    auto&      data       = Fixture::two_blobs();
    const auto n_features = std::size_t{2};

    expect_same_medoids_for_any_thread_count<ffcl::FasterMSC>(data, n_features, 2);
    expect_same_medoids_for_any_thread_count<ffcl::FasterMSC>(data, n_features, 3);
}

// FasterMSC with two medoids stores the distances by medoid position and starts from the silhouette
// loss (the sum of nearest-over-second-nearest ratios), not from the total deviation. The first
// comparison after a swap is between two silhouette losses, so the starting value has to be one too.
TEST(KMedoidsTest, FasterMSCTwoMedoidsStartFromTheSilhouetteLoss) {
    auto&      data       = Fixture::two_blobs();
    const auto n_features = std::size_t{2};

    // one medoid per square
    const auto medoids = std::vector<std::size_t>{0, 4};

    auto msc =
        ffcl::FasterMSC<std::vector<dType>::iterator>(std::make_tuple(data.begin(), data.end(), n_features), medoids);

    // the silhouette loss of this start, computed by hand
    auto expected = 0.0;
    for (std::size_t sample_index = 0; sample_index < data.size() / n_features; ++sample_index) {
        auto distances = std::vector<double>{};
        for (const auto medoid : medoids) {
            distances.push_back(Fixture::reference_euclidean_distance(data.data() + sample_index * n_features,
                                                                      data.data() + medoid * n_features,
                                                                      n_features));
        }
        std::sort(distances.begin(), distances.end());
        expected += distances[0] / distances[1];
    }
    EXPECT_NEAR(msc.total_deviation(), expected, 1e-4);
}

// With one medoid every sample is one swap away from every other choice, so the swap-local optimum is the
// global one: the sample of least total distance to the others, whatever the start, with and without the
// precomputed matrix.
TEST(KMedoidsTest, FasterPAMWithOneMedoidMovesToTheSampleOfLeastTotalDistance) {
    const auto n_features = std::size_t{3};
    auto       data       = ffcl::oracle::lattice_samples<double>(60, n_features, 8, 4096);
    const auto n_samples  = data.size() / n_features;

    std::size_t best       = 0;
    auto        best_total = std::numeric_limits<double>::infinity();
    for (std::size_t candidate = 0; candidate < n_samples; ++candidate) {
        const auto total = ffcl::oracle::total_deviation(data, n_features, {candidate});
        if (total < best_total) {
            best_total = total;
            best       = candidate;
        }
    }
    for (const std::size_t start : {std::size_t{0}, std::size_t{17}, std::size_t{59}}) {
        auto on_the_fly = ffcl::KMedoids<double, false>(1, std::vector<std::size_t>{start});
        EXPECT_EQ(on_the_fly.fit<ffcl::FasterPAM>(data.begin(), data.end(), n_features), std::vector<std::size_t>{best})
            << "start " << start;

        auto with_matrix = ffcl::KMedoids<double, true>(1, std::vector<std::size_t>{start});
        EXPECT_EQ(with_matrix.fit<ffcl::FasterPAM>(data.begin(), data.end(), n_features),
                  std::vector<std::size_t>{best})
            << "start " << start << ", precomputed matrix";
    }
}

// Samples (2,2) (0,3) (2,0) (1,3) from medoids {3, 0}: swapping medoid 0 for sample 1 leaves the total
// deviation unchanged, but rounding shows it as -2.2e-16, and the swap back as -2.2e-16 again. Accepting
// any negative change made FasterPAM alternate between {3, 0} and {3, 1} and stop on {3, 0} (total
// deviation 3) instead of moving to {3, 2} (1 + sqrt(2)).
template <bool PrecomputePairwiseDistanceMatrix>
void expect_fasterpam_ignores_swaps_of_equal_loss() {
    const auto data       = std::vector<double>{2, 2, 0, 3, 2, 0, 1, 3};
    const auto n_features = std::size_t{2};
    using KMedoidsType    = ffcl::KMedoids<double, PrecomputePairwiseDistanceMatrix>;

    for (const bool early_stopping : {true, false}) {
        auto kmedoids = KMedoidsType(2, std::vector<std::size_t>{3, 0});
        kmedoids.set_options(typename KMedoidsType::Options().max_iter(50).early_stopping(early_stopping));

        auto medoids = kmedoids.template fit<ffcl::FasterPAM>(data.begin(), data.end(), n_features);
        std::sort(medoids.begin(), medoids.end());

        EXPECT_EQ(medoids, (std::vector<std::size_t>{2, 3}))
            << "early_stopping " << early_stopping << ", precomputed matrix " << PrecomputePairwiseDistanceMatrix;
        EXPECT_NEAR(ffcl::oracle::total_deviation(data, n_features, medoids), 1.0 + std::sqrt(2.0), 1e-12);
    }
}

TEST(KMedoidsTest, FasterPAMIgnoresSwapsOfEqualLoss) {
    expect_fasterpam_ignores_swaps_of_equal_loss<true>();
    expect_fasterpam_ignores_swaps_of_equal_loss<false>();
}

// Samples 0 and 3 share the value 3, samples 1 and 2 the value 0. A medoid's nearest medoid can then be
// another medoid at the same value, and "is this sample a medoid?" was answered from the nearest medoid:
// from {3, 2, 0, 1} FasterMSC swapped sample 0 in a second time and returned {4, 0, 0, 1}. Every start of
// every size must end on distinct medoids, for both algorithms, with and without the precomputed matrix.
template <bool PrecomputePairwiseDistanceMatrix>
void expect_distinct_medoids_with_coinciding_samples() {
    const auto data       = std::vector<double>{3, 0, 0, 3, 1};
    const auto n_samples  = data.size();
    const auto n_features = std::size_t{1};
    using KMedoidsType    = ffcl::KMedoids<double, PrecomputePairwiseDistanceMatrix>;

    // every ordered start: a permutation of the samples and its first n_medoids entries
    auto permutation = std::vector<std::size_t>(n_samples);
    std::iota(permutation.begin(), permutation.end(), std::size_t{0});
    do {
        for (std::size_t n_medoids = 2; n_medoids < n_samples; ++n_medoids) {
            const auto start = std::vector<std::size_t>(permutation.begin(), permutation.begin() + n_medoids);
            for (const bool use_msc : {false, true}) {
                auto kmedoids = KMedoidsType(n_medoids, start);
                auto medoids  = use_msc ? kmedoids.template fit<ffcl::FasterMSC>(data.begin(), data.end(), n_features)
                                        : kmedoids.template fit<ffcl::FasterPAM>(data.begin(), data.end(), n_features);
                std::sort(medoids.begin(), medoids.end());
                EXPECT_EQ(std::adjacent_find(medoids.begin(), medoids.end()), medoids.end())
                    << (use_msc ? "FasterMSC" : "FasterPAM") << " from " << testing::PrintToString(start)
                    << ", precomputed matrix " << PrecomputePairwiseDistanceMatrix;
            }
        }
    } while (std::next_permutation(permutation.begin(), permutation.end()));
}

TEST(KMedoidsTest, CoincidingSamplesNeverBecomeTheSameMedoidTwice) {
    expect_distinct_medoids_with_coinciding_samples<true>();
    expect_distinct_medoids_with_coinciding_samples<false>();
}

// The medoid silhouette is a ratio of distances, so scaling the samples must not change the medoids. The
// ratios used to treat every denominator below the type's epsilon as 0: three groups on a line scaled by
// 2^-27 (float) or 2^-60 (double) ended on other medoids than unscaled. A power of two scales every
// distance exactly, so the fits must agree to the index.
template <typename T>
void expect_fastermsc_does_not_depend_on_the_scale(T small_scale) {
    const auto unscaled   = std::vector<T>{0, 1, 2, 10, 11, 12, 20, 21, 22};
    const auto n_features = std::size_t{1};

    auto scaled = unscaled;
    for (auto& value : scaled) {
        value *= small_scale;
    }
    for (const auto& start : {std::vector<std::size_t>{0, 1}, std::vector<std::size_t>{0, 1, 2}}) {
        for (const bool precompute : {false, true}) {
            const auto fit = [&](const std::vector<T>& data) {
                if (precompute) {
                    auto kmedoids = ffcl::KMedoids<T, true>(start.size(), start);
                    return kmedoids.template fit<ffcl::FasterMSC>(data.begin(), data.end(), n_features);
                }
                auto kmedoids = ffcl::KMedoids<T, false>(start.size(), start);
                return kmedoids.template fit<ffcl::FasterMSC>(data.begin(), data.end(), n_features);
            };
            EXPECT_EQ(fit(scaled), fit(unscaled))
                << start.size() << " medoids, scale " << small_scale << ", precomputed matrix " << precompute;
        }
    }
}

TEST(KMedoidsTest, FasterMSCDoesNotDependOnTheScaleOfTheSamples) {
    expect_fastermsc_does_not_depend_on_the_scale(std::ldexp(1.0F, -27));
    expect_fastermsc_does_not_depend_on_the_scale(std::ldexp(1.0, -60));
}

// Two groups on a line, both starting medoids in the first one. Moving a medoid to the second group is a
// negative change of the total deviation, which wrapped around for unsigned distances: FasterPAM<unsigned>
// stayed at {0, 1} where int and float move to {1, 4}.
template <typename T, bool PrecomputePairwiseDistanceMatrix>
void expect_fasterpam_moves_a_medoid_to_the_second_group() {
    const auto data = std::vector<T>{0, 1, 2, 100, 101, 102};

    auto kmedoids = ffcl::KMedoids<T, PrecomputePairwiseDistanceMatrix>(2, std::vector<std::size_t>{0, 1});
    auto medoids  = kmedoids.template fit<ffcl::FasterPAM>(data.begin(), data.end(), 1);
    std::sort(medoids.begin(), medoids.end());

    EXPECT_EQ(medoids, (std::vector<std::size_t>{1, 4})) << "precomputed matrix " << PrecomputePairwiseDistanceMatrix;
}

TEST(KMedoidsTest, FasterPAMLowersTheTotalDeviationForUnsignedSamples) {
    expect_fasterpam_moves_a_medoid_to_the_second_group<unsigned, true>();
    expect_fasterpam_moves_a_medoid_to_the_second_group<unsigned, false>();
    expect_fasterpam_moves_a_medoid_to_the_second_group<std::uint64_t, true>();
    expect_fasterpam_moves_a_medoid_to_the_second_group<int, true>();
    expect_fasterpam_moves_a_medoid_to_the_second_group<float, true>();
}

// With one medoid the second nearest medoid distance is the largest finite value, and the removal losses
// summed it over the samples: signed overflow for std::int64_t distances (UBSan: "signed integer
// overflow" in compute_losses_with_closest_medoid_removal). The medoid must still move to the sample of
// least total distance, sample 1.
TEST(KMedoidsTest, FasterPAMWithOneMedoidOfIntegralSamplesDoesNotOverflow) {
    const auto data = std::vector<std::int64_t>{0, 1, 2, 100};
    for (const std::size_t start : {std::size_t{0}, std::size_t{3}}) {
        auto with_matrix = ffcl::KMedoids<std::int64_t, true>(1, std::vector<std::size_t>{start});
        EXPECT_EQ(with_matrix.fit<ffcl::FasterPAM>(data.begin(), data.end(), 1), std::vector<std::size_t>{1})
            << "start " << start;

        auto on_the_fly = ffcl::KMedoids<std::int64_t, false>(1, std::vector<std::size_t>{start});
        EXPECT_EQ(on_the_fly.fit<ffcl::FasterPAM>(data.begin(), data.end(), 1), std::vector<std::size_t>{1})
            << "start " << start << ", on the fly";
    }
}

// Every fit starts from the constructor's medoids, or from random ones when there are none, never from the
// previous fit's result. A refit on three samples after a fit on eight threw "an initial KMedoids medoid
// index is out of range" when a fitted medoid was beyond sample 2, and a refit with max_iter(0) returned
// the previous fit's medoids instead of the constructor's.
TEST(KMedoidsTest, ARefitDoesNotStartFromThePreviousFit) {
    auto&      data  = Fixture::two_blobs();
    const auto small = std::vector<dType>{0, 0, 1, 1, 9, 9};

    for (int repeat = 0; repeat < 8; ++repeat) {
        auto kmedoids = ffcl::KMedoids<dType>(2);
        EXPECT_EQ(kmedoids.fit(data.begin(), data.end(), 2).size(), 2u);
        const auto medoids = kmedoids.fit(small.begin(), small.end(), 2);
        ASSERT_EQ(medoids.size(), 2u);
        EXPECT_LT(*std::max_element(medoids.begin(), medoids.end()), 3u);
    }
    const auto start  = std::vector<std::size_t>{0, 1};
    auto       seeded = ffcl::KMedoids<dType>(2, start);
    EXPECT_NE(seeded.fit(data.begin(), data.end(), 2), start);

    seeded.set_options(ffcl::KMedoids<dType>::Options().max_iter(0));
    EXPECT_EQ(seeded.fit(data.begin(), data.end(), 2), start);
}

// One medoid: the medoid silhouette is 1 for every sample whichever sample the medoid is (there is no
// second medoid), so FasterMSC keeps its start instead of swapping on ratios against a stand-in d2.
TEST(KMedoidsTest, FasterMSCWithOneMedoidKeepsItsStart) {
    auto&      data       = Fixture::two_blobs();
    const auto n_features = std::size_t{2};

    for (const std::size_t start : {std::size_t{0}, std::size_t{5}}) {
        auto msc = ffcl::FasterMSC<std::vector<dType>::iterator>(std::make_tuple(data.begin(), data.end(), n_features),
                                                                 std::vector<std::size_t>{start});
        EXPECT_EQ(msc.total_deviation(), 0.0F);
        EXPECT_EQ(msc.step(), std::vector<std::size_t>{start});

        auto kmedoids = ffcl::KMedoids<dType>(1, std::vector<std::size_t>{start});
        EXPECT_EQ(kmedoids.fit<ffcl::FasterMSC>(data.begin(), data.end(), n_features), std::vector<std::size_t>{start});
    }
}

// Above two medoids the start has to be the silhouette loss too: the restarts are ranked by it, and a
// restart that never swaps would otherwise report its total deviation against the silhouette losses of
// the others.
TEST(KMedoidsTest, FasterMSCThreeMedoidsStartFromTheSilhouetteLoss) {
    auto&      data       = Fixture::two_blobs();
    const auto n_features = std::size_t{2};
    const auto medoids    = std::vector<std::size_t>{0, 4, 6};

    auto msc =
        ffcl::FasterMSC<std::vector<dType>::iterator>(std::make_tuple(data.begin(), data.end(), n_features), medoids);

    auto expected = 0.0;
    for (std::size_t sample_index = 0; sample_index < data.size() / n_features; ++sample_index) {
        auto distances = std::vector<double>{};
        for (const auto medoid : medoids) {
            distances.push_back(Fixture::reference_euclidean_distance(data.data() + sample_index * n_features,
                                                                      data.data() + medoid * n_features,
                                                                      n_features));
        }
        std::sort(distances.begin(), distances.end());
        expected += distances[1] > 0.0 ? distances[0] / distances[1] : 0.0;
    }
    EXPECT_NEAR(msc.total_deviation(), expected, 1e-4);
}

// "Is this sample already a medoid?" has to compare the sample index with the sample index of its
// nearest medoid, not with the position of that medoid in the list. The two coincide only when the
// medoids happen to start at sample 0 in order. Starting from {4, 5}, both medoids sit in the second
// square and sample 0 is a real candidate whose index equals the position of its nearest medoid, so the
// old test skipped it.
TEST(KMedoidsTest, BothAlgorithmsLeaveAStartWithBothMedoidsInOneSquare) {
    auto&      data       = Fixture::two_blobs();
    const auto n_features = std::size_t{2};

    for (const auto algorithm : {0, 1}) {
        auto kmedoids = ffcl::KMedoids<dType>(2, std::vector<std::size_t>{4, 5});

        const auto indices = algorithm == 0 ? kmedoids.fit<ffcl::FasterPAM>(data.begin(), data.end(), n_features)
                                            : kmedoids.fit<ffcl::FasterMSC>(data.begin(), data.end(), n_features);

        ASSERT_EQ(indices.size(), 2u);
        EXPECT_NE(indices[0] < 4, indices[1] < 4)
            << "algorithm " << algorithm << " left both medoids in one square: " << indices[0] << " and " << indices[1];
    }
}

// The precomputed pairwise distance matrix is the optimisation KMedoids relies on; its entries must
// match the distances the algorithms compute directly.
TEST(KMedoidsTest, PairwiseDistanceMatrixMatchesDirectDistances) {
    auto&      data       = Fixture::two_blobs();
    const auto n_features = std::size_t{2};

    const auto matrix =
        ffcl::datastruct::PairwiseDistanceMatrix<decltype(data.begin())>(data.begin(), data.end(), n_features);

    const auto n_samples = data.size() / n_features;

    for (std::size_t i = 0; i < n_samples; ++i) {
        for (std::size_t j = 0; j < i; ++j) {
            const auto expected =
                ffcl::common::math::heuristics::euclidean_distance(data.begin() + i * n_features,
                                                                   data.begin() + (i + 1) * n_features,
                                                                   data.begin() + j * n_features,
                                                                   data.begin() + (j + 1) * n_features);

            EXPECT_NEAR(matrix(i, j), expected, 1e-5f) << "pair (" << i << ", " << j << ")";
            EXPECT_NEAR(matrix(j, i), expected, 1e-5f) << "pair (" << j << ", " << i << ")";
        }
    }
}

// ------------------------------------------------------------------------------------------------
//  Against a brute-force optimum, every entry point, the options
// ------------------------------------------------------------------------------------------------

namespace Oracle = ffcl::oracle;

// Every subset of `k` sample indices, in lexicographic order.
inline auto all_subsets(std::size_t n_samples, std::size_t k) -> std::vector<std::vector<std::size_t>> {
    auto subsets = std::vector<std::vector<std::size_t>>{};
    auto current = std::vector<std::size_t>(k);
    std::iota(current.begin(), current.end(), std::size_t{0});

    while (true) {
        subsets.push_back(current);
        auto position = k;
        while (position > 0 && current[position - 1] == n_samples - k + position - 1) {
            --position;
        }
        if (position == 0) {
            return subsets;
        }
        ++current[position - 1];
        for (auto next = position; next < k; ++next) {
            current[next] = current[next - 1] + 1;
        }
    }
}

// The FasterMSC loss: the sum over the samples of nearest / second nearest medoid distance.
template <typename T>
auto medoid_silhouette_loss(const std::vector<T>& data, std::size_t n_features, const std::vector<std::size_t>& medoids)
    -> double {
    auto loss = 0.0;
    for (std::size_t index = 0; index < data.size() / n_features; ++index) {
        auto distances = std::vector<double>{};
        for (const auto medoid : medoids) {
            distances.push_back(Oracle::distance(data, n_features, index, medoid));
        }
        std::sort(distances.begin(), distances.end());
        loss += distances[1] > 0 ? distances[0] / distances[1] : 0.0;
    }
    return loss;
}

template <typename Loss>
auto brute_force_minimum(std::size_t n_samples, std::size_t k, const Loss& loss) -> double {
    auto best = std::numeric_limits<double>::infinity();
    for (const auto& subset : all_subsets(n_samples, k)) {
        best = std::min(best, loss(subset));
    }
    return best;
}

// On three well separated blobs both algorithms reach the global optimum of their own loss, which a
// brute force over every set of three medoids finds, from a start with every medoid in the same blob.
template <typename T>
void expect_kmedoids_reach_the_brute_force_optimum() {
    for (const std::size_t n_features : {1u, 2u, 3u, 5u}) {
        auto blobs =
            Oracle::make_blobs<T>({6, 6, 6}, n_features, static_cast<std::uint32_t>(70 + n_features), 20.0, 3.0);

        auto&      data  = blobs.data;
        const auto n     = data.size() / n_features;
        const auto start = std::vector<std::size_t>{0, 3, 6};  // samples 0, 3 and 6 all belong to blob 0

        const auto deviation_of = [&](const std::vector<std::size_t>& medoids) {
            return Oracle::total_deviation(data, n_features, medoids);
        };
        const auto silhouette_of = [&](const std::vector<std::size_t>& medoids) {
            return medoid_silhouette_loss(data, n_features, medoids);
        };
        const auto context = std::string{"features "} + std::to_string(n_features);

        auto       pam         = ffcl::KMedoids<T>(3, start);
        const auto pam_medoids = pam.template fit<ffcl::FasterPAM>(data.begin(), data.end(), n_features);
        EXPECT_NEAR(deviation_of(pam_medoids), brute_force_minimum(n, 3, deviation_of), 1e-4)
            << "FasterPAM, " << context;

        auto       msc         = ffcl::KMedoids<T>(3, start);
        const auto msc_medoids = msc.template fit<ffcl::FasterMSC>(data.begin(), data.end(), n_features);
        EXPECT_NEAR(silhouette_of(msc_medoids), brute_force_minimum(n, 3, silhouette_of), 1e-4)
            << "FasterMSC, " << context;

        // and the labels are the blobs
        EXPECT_TRUE(Oracle::same_partition(pam.predict(data.begin(), data.end(), n_features), blobs.blob_of))
            << context;
        EXPECT_TRUE(Oracle::same_partition(msc.predict(data.begin(), data.end(), n_features), blobs.blob_of))
            << context;
    }
}

TEST(KMedoidsTest, ReachTheBruteForceOptimumForFloatFeatures) {
    expect_kmedoids_reach_the_brute_force_optimum<float>();
}

TEST(KMedoidsTest, ReachTheBruteForceOptimumForDoubleFeatures) {
    expect_kmedoids_reach_the_brute_force_optimum<double>();
}

// Integral features are measured with the Manhattan distance (see the README), and the optimum is the
// Manhattan one.
TEST(KMedoidsTest, ReachTheManhattanOptimumForIntegerFeatures) {
    using T = std::int32_t;

    for (const std::size_t n_features : {1u, 2u, 3u}) {
        auto blobs =
            Oracle::make_blobs<T>({6, 6, 6}, n_features, static_cast<std::uint32_t>(80 + n_features), 100.0, 16.0);

        auto&      data    = blobs.data;
        auto       pam     = ffcl::KMedoids<T>(3, std::vector<std::size_t>{0, 3, 6});
        const auto medoids = pam.template fit<ffcl::FasterPAM>(data.begin(), data.end(), n_features);

        const auto deviation_of = [&](const std::vector<std::size_t>& candidate) {
            return Oracle::total_deviation(data, n_features, candidate);
        };
        EXPECT_NEAR(deviation_of(medoids), brute_force_minimum(data.size() / n_features, 3, deviation_of), 1e-9)
            << "features " << n_features;
    }
}

// The four ways to run the same fit - with or without the precomputed matrix, from the samples or from a
// matrix the caller built - give the same medoids, and predict/forward agree between the sample and the
// matrix entry points and with the nearest-medoid oracle.
TEST(KMedoidsTest, EveryEntryPointGivesTheSameResult) {
    using T               = double;
    using SamplesIterator = std::vector<T>::iterator;
    const auto n_features = std::size_t{3};
    auto       data       = Oracle::lattice_samples<T>(80, n_features, 31, 1024);
    const auto start      = std::vector<std::size_t>{0, 1, 2, 3};

    for (const bool use_msc : {false, true}) {
        const auto fit_samples = [&](auto& kmedoids) {
            return use_msc ? kmedoids.template fit<ffcl::FasterMSC>(data.begin(), data.end(), n_features)
                           : kmedoids.template fit<ffcl::FasterPAM>(data.begin(), data.end(), n_features);
        };
        auto precomputed = ffcl::KMedoids<T, true>(4, start);
        auto on_the_fly  = ffcl::KMedoids<T, false>(4, start);
        auto from_matrix = ffcl::KMedoids<T>(4, start);

        const auto matrix =
            ffcl::datastruct::PairwiseDistanceMatrix<SamplesIterator>(data.begin(), data.end(), n_features);

        const auto expected = fit_samples(precomputed);
        EXPECT_EQ(fit_samples(on_the_fly), expected) << (use_msc ? "FasterMSC" : "FasterPAM");
        EXPECT_EQ(use_msc ? from_matrix.template fit<ffcl::FasterMSC>(matrix)
                          : from_matrix.template fit<ffcl::FasterPAM>(matrix),
                  expected)
            << (use_msc ? "FasterMSC" : "FasterPAM");

        const auto labels    = precomputed.predict(data.begin(), data.end(), n_features);
        const auto distances = precomputed.forward(data.begin(), data.end(), n_features);

        EXPECT_EQ(from_matrix.predict(matrix), labels);
        ASSERT_EQ(labels.size(), 80u);
        ASSERT_EQ(distances.size(), 80u);

        const auto matrix_distances = from_matrix.forward(matrix);
        ASSERT_EQ(matrix_distances.size(), 80u);

        for (std::size_t index = 0; index < 80; ++index) {
            auto best          = std::size_t{0};
            auto best_distance = std::numeric_limits<double>::infinity();
            for (std::size_t position = 0; position < expected.size(); ++position) {
                const auto distance = Oracle::distance(data, n_features, index, expected[position]);
                if (distance < best_distance) {
                    best_distance = distance;
                    best          = position;
                }
            }
            EXPECT_EQ(labels[index], best) << "sample " << index;
            EXPECT_NEAR(distances[index], best_distance, 1e-9) << "sample " << index;
            EXPECT_NEAR(matrix_distances[index], best_distance, 1e-9) << "sample " << index;
        }
    }
}

// The fitted medoids are sample indices of the fitted data. predict and forward used to read the sample at
// each of those indices in the range they were given, so a shorter range was read past its end (medoid 6
// of a 3-sample range) and another range of the same size was labelled against whatever samples sat at
// those positions. A fit on samples keeps the medoid coordinates and labels any range against them.
TEST(KMedoidsTest, PredictAndForwardOnNewSamplesUseTheFittedMedoids) {
    auto&      data       = Fixture::two_blobs();
    const auto n_features = std::size_t{2};

    for (const bool precompute : {true, false}) {
        const auto start = std::vector<std::size_t>{1, 6};

        auto precomputed = ffcl::KMedoids<dType, true>(2, start, ffcl::KMedoids<dType, true>::Options().max_iter(0));
        auto on_the_fly  = ffcl::KMedoids<dType, false>(2, start, ffcl::KMedoids<dType, false>::Options().max_iter(0));
        const auto& fitted_medoids = precompute ? precomputed.fit(data.begin(), data.end(), n_features)
                                                : on_the_fly.fit(data.begin(), data.end(), n_features);
        ASSERT_EQ(fitted_medoids, start);

        const auto predict = [&](std::vector<dType>& samples) {
            return precompute ? precomputed.predict(samples.begin(), samples.end(), n_features)
                              : on_the_fly.predict(samples.begin(), samples.end(), n_features);
        };
        const auto forward = [&](std::vector<dType>& samples) {
            return precompute ? precomputed.forward(samples.begin(), samples.end(), n_features)
                              : on_the_fly.forward(samples.begin(), samples.end(), n_features);
        };
        // fewer samples than the largest medoid index, and the two squares in the other order
        for (auto samples : {std::vector<dType>{0.0f, 0.0f, 8.0f, 8.0f, 0.1f, 0.1f},
                             std::vector<dType>{9, 9, 9, 9, 9, 9, 9, 9, 0, 0, 0, 0, 0, 0, 0, 0}}) {
            const auto labels    = predict(samples);
            const auto distances = forward(samples);
            const auto n_samples = samples.size() / n_features;
            ASSERT_EQ(labels.size(), n_samples);
            ASSERT_EQ(distances.size(), n_samples);

            for (std::size_t index = 0; index < n_samples; ++index) {
                auto best          = std::size_t{0};
                auto best_distance = std::numeric_limits<double>::infinity();
                for (std::size_t position = 0; position < start.size(); ++position) {
                    const auto dx = static_cast<double>(samples[index * 2]) - data[start[position] * 2];
                    const auto dy = static_cast<double>(samples[index * 2 + 1]) - data[start[position] * 2 + 1];
                    if (std::sqrt(dx * dx + dy * dy) < best_distance) {
                        best_distance = std::sqrt(dx * dx + dy * dy);
                        best          = position;
                    }
                }
                EXPECT_EQ(labels[index], best) << "sample " << index;
                EXPECT_NEAR(distances[index], best_distance, 1e-5) << "sample " << index;
            }
        }
        // the medoid coordinates are rows of the fitted feature count
        if (precompute) {
            EXPECT_THROW(precomputed.predict(data.begin(), data.end(), 1), std::invalid_argument);
            EXPECT_THROW(precomputed.forward(data.begin(), data.end(), 4), std::invalid_argument);
        } else {
            EXPECT_THROW(on_the_fly.predict(data.begin(), data.end(), 4), std::invalid_argument);
            EXPECT_THROW(on_the_fly.forward(data.begin(), data.end(), 1), std::invalid_argument);
        }
    }
}

// A pairwise distance matrix holds no coordinates, so the matrix forms and the forms after a fit on a matrix
// can only label the fitted samples again, and constructor medoids have to be indices of the samples given.
TEST(KMedoidsTest, PredictAndForwardWithoutCoordinatesNeedTheFittedSamples) {
    using SamplesIterator = std::vector<dType>::iterator;

    auto&      data       = Fixture::two_blobs();
    const auto n_features = std::size_t{2};
    auto       fewer      = std::vector<dType>{0.0f, 0.0f, 8.0f, 8.0f, 0.1f, 0.1f};

    const auto matrix       = ffcl::datastruct::PairwiseDistanceMatrix<SamplesIterator>(data.begin(), data.end(), 2);
    const auto fewer_matrix = ffcl::datastruct::PairwiseDistanceMatrix<SamplesIterator>(fewer.begin(), fewer.end(), 2);

    auto from_samples = ffcl::KMedoids<dType>(2, std::vector<std::size_t>{1, 6});
    from_samples.fit(data.begin(), data.end(), n_features);
    EXPECT_EQ(from_samples.predict(matrix), from_samples.predict(data.begin(), data.end(), n_features));
    EXPECT_THROW(from_samples.predict(fewer_matrix), std::invalid_argument);
    EXPECT_THROW(from_samples.forward(fewer_matrix), std::invalid_argument);

    auto from_matrix = ffcl::KMedoids<dType>(2, std::vector<std::size_t>{1, 6});
    from_matrix.fit(matrix);
    EXPECT_EQ(from_matrix.predict(data.begin(), data.end(), n_features), from_samples.predict(matrix));
    EXPECT_THROW(from_matrix.predict(fewer.begin(), fewer.end(), n_features), std::invalid_argument);
    EXPECT_THROW(from_matrix.forward(fewer.begin(), fewer.end(), n_features), std::invalid_argument);
    EXPECT_THROW(from_matrix.predict(fewer_matrix), std::invalid_argument);

    // not fitted: medoid 6 is not a sample of a 3-sample range
    const auto unfitted = ffcl::KMedoids<dType>(2, std::vector<std::size_t>{1, 6});
    EXPECT_THROW(unfitted.predict(fewer.begin(), fewer.end(), n_features), std::invalid_argument);
    EXPECT_THROW(unfitted.forward(fewer_matrix), std::invalid_argument);
    EXPECT_EQ(unfitted.predict(data.begin(), data.end(), n_features).size(), 8u);
}

// As many medoids as samples: every sample is its own medoid.
TEST(KMedoidsTest, AsManyMedoidsAsSamplesMakesEverySampleAMedoid) {
    auto& data = Fixture::two_blobs();

    for (const bool use_msc : {false, true}) {
        auto kmedoids = ffcl::KMedoids<dType>(8);
        auto medoids  = use_msc ? kmedoids.fit<ffcl::FasterMSC>(data.begin(), data.end(), 2)
                                : kmedoids.fit<ffcl::FasterPAM>(data.begin(), data.end(), 2);
        std::sort(medoids.begin(), medoids.end());
        EXPECT_EQ(medoids, Fixture::make_indices(8));

        for (const auto distance : kmedoids.forward(data.begin(), data.end(), 2)) {
            EXPECT_EQ(distance, 0.0f);
        }
    }
}

// max_iter(0) runs no swap: the result is the starting medoids, not an empty set that makes predict()
// silently return nothing.
TEST(KMedoidsTest, MaxIterZeroKeepsTheStartingMedoids) {
    auto&      data  = Fixture::two_blobs();
    const auto start = std::vector<std::size_t>{0, 4};

    for (const bool use_msc : {false, true}) {
        auto kmedoids = ffcl::KMedoids<dType>(2, start);
        kmedoids.set_options(ffcl::KMedoids<dType>::Options().max_iter(0));

        const auto medoids = use_msc ? kmedoids.fit<ffcl::FasterMSC>(data.begin(), data.end(), 2)
                                     : kmedoids.fit<ffcl::FasterPAM>(data.begin(), data.end(), 2);
        EXPECT_EQ(medoids, start) << (use_msc ? "FasterMSC" : "FasterPAM");
        EXPECT_EQ(kmedoids.predict(data.begin(), data.end(), 2).size(), 8u) << (use_msc ? "FasterMSC" : "FasterPAM");
    }
}

// The degenerate options below used to crash, so each one runs in a child process. It exits with 0 only
// when both entry points (samples and distance matrix) reject the option with std::invalid_argument.
[[noreturn]] void fit_kmedoids_and_exit(std::size_t                     n_medoids,
                                        std::size_t                     n_init,
                                        const std::vector<std::size_t>& start) {
    Oracle::disable_core_dumps();

    auto&      data   = Fixture::two_blobs();
    const auto matrix = ffcl::datastruct::PairwiseDistanceMatrix<decltype(data.begin())>(data.begin(), data.end(), 2);

    const auto make_kmedoids = [&]() {
        auto kmedoids = start.empty() ? std::make_unique<ffcl::KMedoids<dType>>(n_medoids)
                                      : std::make_unique<ffcl::KMedoids<dType>>(n_medoids, start);
        kmedoids->set_options(ffcl::KMedoids<dType>::Options().n_init(n_init));
        return kmedoids;
    };
    try {
        make_kmedoids()->fit(data.begin(), data.end(), 2);
        std::exit(1);
    } catch (const std::invalid_argument&) {
    }
    try {
        make_kmedoids()->fit(matrix);
        std::exit(2);
    } catch (const std::invalid_argument&) {
    }
    std::exit(0);
}

TEST(KMedoidsTest, NInitZeroIsRejected) {
    GTEST_FLAG_SET(death_test_style, "threadsafe");

    EXPECT_EXIT(fit_kmedoids_and_exit(2, 0, {}), ::testing::ExitedWithCode(0), "")
        << "KMedoids with Options().n_init(0) was not rejected";
}

TEST(KMedoidsTest, ZeroMedoidsAreRejected) {
    GTEST_FLAG_SET(death_test_style, "threadsafe");

    EXPECT_EXIT(fit_kmedoids_and_exit(0, 1, {}), ::testing::ExitedWithCode(0), "") << "KMedoids(0) was not rejected";
}

// User-provided starting medoids are sample indices: one out of range has to be rejected, not read past
// the end of the distance matrix; a start with fewer or more medoids than requested, or with the same
// sample twice, is not a valid start either.
TEST(KMedoidsTest, InvalidStartingMedoidsAreRejected) {
    GTEST_FLAG_SET(death_test_style, "threadsafe");

    EXPECT_EXIT(fit_kmedoids_and_exit(2, 1, {0, 50}), ::testing::ExitedWithCode(0), "")
        << "KMedoids(2, {0, 50}) on 8 samples: the out-of-range medoid 50 was not rejected";
    EXPECT_EXIT(fit_kmedoids_and_exit(3, 1, {3, 5}), ::testing::ExitedWithCode(0), "")
        << "KMedoids(3, {3, 5}): two starting medoids for three requested were not rejected";
    EXPECT_EXIT(fit_kmedoids_and_exit(2, 1, {3, 5, 6}), ::testing::ExitedWithCode(0), "")
        << "KMedoids(2, {3, 5, 6}): three starting medoids for two requested were not rejected";
    EXPECT_EXIT(fit_kmedoids_and_exit(2, 1, {3, 3}), ::testing::ExitedWithCode(0), "")
        << "KMedoids(2, {3, 3}): a repeated starting medoid was not rejected";
}

// --- ties and duplicates (local optimum, distinct medoids) ---------------------------------------------

// `n_medoids` distinct sample indices drawn from a fixed seed.
auto draw_medoids(std::size_t n_samples, std::size_t n_medoids, std::uint32_t seed) -> std::vector<std::size_t> {
    auto engine = std::mt19937{seed};
    auto chosen = std::vector<std::size_t>{};
    while (chosen.size() < n_medoids) {
        const auto candidate = static_cast<std::size_t>(engine() % n_samples);
        if (std::find(chosen.begin(), chosen.end(), candidate) == chosen.end()) {
            chosen.push_back(candidate);
        }
    }
    return chosen;
}

// Coordinates drawn from `levels` values per feature: many equal distances. With `distinct`, no two rows coincide.
template <typename T>
auto few_levels_samples(std::size_t   n_samples,
                        std::size_t   n_features,
                        std::uint32_t seed,
                        std::uint32_t levels,
                        bool          distinct) -> std::vector<T> {
    auto engine = std::mt19937{seed};
    auto data   = std::vector<T>{};
    while (data.size() < n_samples * n_features) {
        auto row = std::vector<T>(n_features);
        for (auto& value : row) {
            value = static_cast<T>(engine() % levels);
        }
        bool seen = false;
        for (std::size_t first = 0; distinct && first < data.size(); first += n_features) {
            seen = seen || std::equal(row.begin(), row.end(), data.begin() + static_cast<std::ptrdiff_t>(first));
        }
        if (!seen) {
            data.insert(data.end(), row.begin(), row.end());
        }
    }
    return data;
}

template <typename T, template <typename> class Algorithm>
auto fit_from(const std::vector<T>&           data,
              std::size_t                     n_features,
              const std::vector<std::size_t>& start,
              bool                            precompute) -> std::vector<std::size_t> {
    if (precompute) {
        auto kmedoids = ffcl::KMedoids<T, true>(start.size(), start);
        return kmedoids.template fit<Algorithm>(data.begin(), data.end(), n_features);
    }
    auto kmedoids = ffcl::KMedoids<T, false>(start.size(), start);
    return kmedoids.template fit<Algorithm>(data.begin(), data.end(), n_features);
}

void expect_valid_medoids(const std::vector<std::size_t>& medoids,
                          std::size_t                     n_medoids,
                          std::size_t                     n_samples,
                          const std::string&              label) {
    ASSERT_EQ(medoids.size(), n_medoids) << label;
    for (const auto medoid : medoids) {
        ASSERT_LT(medoid, n_samples) << label;
    }
    auto sorted = medoids;
    std::sort(sorted.begin(), sorted.end());
    ASSERT_EQ(std::adjacent_find(sorted.begin(), sorted.end()), sorted.end())
        << label << ": a sample is a medoid twice";
}

// Every way of swapping one medoid for one non-medoid sample.
auto single_swaps(std::size_t n_samples, const std::vector<std::size_t>& medoids)
    -> std::vector<std::vector<std::size_t>> {
    auto swaps = std::vector<std::vector<std::size_t>>{};
    for (std::size_t position = 0; position < medoids.size(); ++position) {
        for (std::size_t candidate = 0; candidate < n_samples; ++candidate) {
            if (std::find(medoids.begin(), medoids.end(), candidate) != medoids.end()) {
                continue;
            }
            auto swapped      = medoids;
            swapped[position] = candidate;
            swaps.push_back(std::move(swapped));
        }
    }
    return swaps;
}

// No single swap lowers the total deviation (FasterPAM) by more than a relative 1e-6, or the silhouette loss
// (FasterMSC) by more than 1e-6 per sample, every value scored in double.
template <typename T>
void expect_strict_local_optimum(const std::vector<T>&           data,
                                 std::size_t                     n_features,
                                 const std::vector<std::size_t>& medoids,
                                 bool                            silhouette,
                                 const std::string&              label) {
    const auto n_samples = data.size() / n_features;

    if (silhouette) {
        const auto current = medoid_silhouette_loss(data, n_features, medoids);
        for (const auto& swapped : single_swaps(n_samples, medoids)) {
            ASSERT_GE(medoid_silhouette_loss(data, n_features, swapped),
                      current - 1e-6 * static_cast<double>(n_samples))
                << label << ": a swap still lowers the silhouette loss, to " << testing::PrintToString(swapped);
        }
        return;
    }
    const auto current = Oracle::total_deviation(data, n_features, medoids);
    for (const auto& swapped : single_swaps(n_samples, medoids)) {
        ASSERT_GE(Oracle::total_deviation(data, n_features, swapped), current * (1.0 - 1e-6))
            << label << ": a swap still lowers the total deviation, to " << testing::PrintToString(swapped);
    }
}

struct TiedStart {
    std::vector<double>      data;
    std::size_t              n_features;
    std::vector<std::size_t> start;
};

// Ties are common on small or regular data: the two samples of a two-sample cluster are equally good medoids of
// it. A tie must not be applied as an improvement. When rounding made a tie come out as a tiny gain, a pass
// swapped back and forth between the tied medoids, the restart driver saw the medoids it started the pass with
// and stopped, short of a local optimum.
template <typename T, template <typename> class Algorithm>
void expect_local_optimum_on_tied_data(bool silhouette, const std::vector<TiedStart>& tied_starts) {
    for (std::size_t case_index = 0; case_index < tied_starts.size(); ++case_index) {
        const auto& tied = tied_starts[case_index];
        // `tied.data` is double; the vector is the algorithm's feature type, so the narrowing is explicit.
        auto data = std::vector<T>(tied.data.size());
        std::transform(tied.data.begin(), tied.data.end(), data.begin(), [](double value) {
            return static_cast<T>(value);
        });
        for (const bool precompute : {true, false}) {
            const auto label   = "case " + std::to_string(case_index) + ", precompute " + std::to_string(precompute);
            const auto medoids = fit_from<T, Algorithm>(data, tied.n_features, tied.start, precompute);
            expect_valid_medoids(medoids, tied.start.size(), data.size() / tied.n_features, label);
            expect_strict_local_optimum(data, tied.n_features, medoids, silhouette, label);
        }
    }
    // Lattice data with few levels per feature: many equal distances. For the silhouette loss the rows are
    // distinct: two medoids at the same coordinates make a 0 / 0 ratio.
    for (std::uint32_t seed = 0; seed < 120; ++seed) {
        const std::size_t n_samples  = 5 + seed % 5;
        const std::size_t n_features = 1 + seed % 3;
        const std::size_t n_medoids  = 2 + seed % (n_samples - 2);

        const auto data  = few_levels_samples<T>(n_samples,
                                                 n_features,
                                                 1000 + seed,
                                                 silhouette ? (n_features == 1 ? 12 : 4) : 3 + seed % 3,
                                                 silhouette);
        const auto start = draw_medoids(n_samples, n_medoids, 2000 + seed);
        const auto label = "lattice seed " + std::to_string(seed);

        const auto medoids = fit_from<T, Algorithm>(data, n_features, start, true);
        expect_valid_medoids(medoids, n_medoids, n_samples, label);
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

TEST(KMedoidsTest, FasterPAMTiesDoNotStopTheSwapsShortOfALocalOptimum) {
    expect_local_optimum_on_tied_data<float, ffcl::FasterPAM>(false, kPAMTiedStarts);
    expect_local_optimum_on_tied_data<double, ffcl::FasterPAM>(false, kPAMTiedStarts);
}

TEST(KMedoidsTest, FasterMSCTiesDoNotStopTheSwapsShortOfALocalOptimum) {
    expect_local_optimum_on_tied_data<float, ffcl::FasterMSC>(true, kMSCTiedStarts);
    expect_local_optimum_on_tied_data<double, ffcl::FasterMSC>(true, kMSCTiedStarts);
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
        expect_valid_medoids(medoids, 4, 5, "coinciding medoids, precompute " + std::to_string(precompute));
    }
    // three levels per feature on 11 samples: every sample has duplicates
    for (const std::size_t n_features : {1u, 2u}) {
        for (const std::uint32_t seed : {1u, 2u, 3u}) {
            constexpr std::size_t kSamples = 11;

            const auto data = few_levels_samples<T>(kSamples,
                                                    n_features,
                                                    seed * 7 + static_cast<std::uint32_t>(n_features),
                                                    3,
                                                    false);

            for (std::size_t n_medoids = 2; n_medoids <= kSamples; ++n_medoids) {
                const auto start =
                    draw_medoids(kSamples, n_medoids, seed * 131 + static_cast<std::uint32_t>(n_medoids));
                for (const bool precompute : {true, false}) {
                    const auto label = std::to_string(n_features) + " features, " + std::to_string(n_medoids) +
                                       " medoids, seed " + std::to_string(seed) + ", precompute " +
                                       std::to_string(precompute);
                    expect_valid_medoids(fit_from<T, Algorithm>(data, n_features, start, precompute),
                                         n_medoids,
                                         kSamples,
                                         label);
                }
            }
        }
    }
}

TEST(KMedoidsTest, FasterPAMMedoidsStayDistinctOnDuplicateSamples) {
    expect_distinct_medoids_on_duplicate_samples<float, ffcl::FasterPAM>();
    expect_distinct_medoids_on_duplicate_samples<double, ffcl::FasterPAM>();
}

TEST(KMedoidsTest, FasterMSCMedoidsStayDistinctOnDuplicateSamples) {
    expect_distinct_medoids_on_duplicate_samples<float, ffcl::FasterMSC>();
    expect_distinct_medoids_on_duplicate_samples<double, ffcl::FasterMSC>();
}

// A fit needs at least one feature: with zero features every distance is zero and any start is "optimal".
TEST(KMedoidsTest, ZeroFeaturesAreRejected) {
    auto buffer   = std::vector<float>(5);
    auto kmedoids = ffcl::KMedoids<float>(2);
    EXPECT_THROW(kmedoids.fit<ffcl::FasterPAM>(buffer.begin(), buffer.end(), 0), std::invalid_argument);
    EXPECT_THROW(kmedoids.fit<ffcl::FasterMSC>(buffer.begin(), buffer.end(), 0), std::invalid_argument);
}

// `Options::seed` seeds the engine every random start of a fit is drawn from. With `max_iter(0)` a fit returns its
// best start, so the starts themselves are compared: the same seed draws the same medoids, in a new instance or after
// `set_options`, and another seed draws others. The full fit is then the same too.
TEST(KMedoidsTest, ASeedReproducesTheStarts) {
    auto data = Fixture::uniform_samples(300, 2, 0.0F, 10.0F);

    using OptionsType = ffcl::KMedoids<dType>::Options;

    const auto fit_with = [&](const OptionsType& options) {
        auto kmedoids = ffcl::KMedoids<dType>(5, options);
        return kmedoids.fit(data.begin(), data.end(), 2);
    };
    const auto first = fit_with(OptionsType().n_init(3).max_iter(0).seed(7));
    ASSERT_EQ(first.size(), 5u);

    EXPECT_EQ(fit_with(OptionsType().n_init(3).max_iter(0).seed(7)), first);
    EXPECT_NE(fit_with(OptionsType().n_init(3).max_iter(0).seed(8)), first);

    // `set_options` copies the seed with the other fields
    auto kmedoids = ffcl::KMedoids<dType>(5);
    kmedoids.set_options(OptionsType().n_init(3).max_iter(0).seed(7));
    EXPECT_EQ(kmedoids.fit(data.begin(), data.end(), 2), first);

    EXPECT_EQ(fit_with(OptionsType().n_init(3).seed(7)), fit_with(OptionsType().n_init(3).seed(7)));
}

}  // namespace
