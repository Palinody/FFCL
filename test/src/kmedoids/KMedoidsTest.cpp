#include <gtest/gtest.h>

#include "ffcl/kmedoids/KMedoids.hpp"

#include "base_fixtures/ClusteringFixtures.hpp"
#include "base_fixtures/OracleFixtures.hpp"

#include <algorithm>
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

}  // namespace
