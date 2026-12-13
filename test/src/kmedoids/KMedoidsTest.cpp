#include <gtest/gtest.h>

#include "ffcl/kmedoids/KMedoids.hpp"

#include "base_fixtures/ClusteringFixtures.hpp"

#include "ffcl/common/Views.hpp"

#include <random>
#include <tuple>
#include <type_traits>
#include <vector>

#if defined(_OPENMP) && defined(THREADS_ENABLED) && THREADS_ENABLED == true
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

    const auto medoid_indices = kmedoids.fit(ffcl::make_samples_view(data, n_features));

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
    kmedoids.fit(ffcl::make_samples_view(data, n_features));

    const auto predictions = kmedoids.predict(ffcl::make_samples_view(data, n_features));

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

            const auto indices = kmedoids.template fit<Algorithm>(ffcl::make_samples_view(data, n_features));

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
        const auto indices  = algorithm == 0 ? kmedoids.fit<ffcl::FasterPAM>(ffcl::make_samples_view(data, n_features))
                                             : kmedoids.fit<ffcl::FasterMSC>(ffcl::make_samples_view(data, n_features));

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
    const auto fit_with_threads = [&]([[maybe_unused]] int n_threads) {
        auto kmedoids = ffcl::KMedoids<dType>(k, initial_medoids);
        kmedoids.set_options(typename ffcl::KMedoids<dType>::Options().max_iter(100));

#if defined(_OPENMP) && defined(THREADS_ENABLED) && THREADS_ENABLED == true
        const auto previous_threads = omp_get_max_threads();
        omp_set_num_threads(n_threads);
#endif
        const auto medoids = kmedoids.fit<Algorithm>(ffcl::make_samples_view(data, n_features));
#if defined(_OPENMP) && defined(THREADS_ENABLED) && THREADS_ENABLED == true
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

// A swap pass that applies nothing leaves nothing for the next pass to evaluate, so the extra passes that
// patience (or early stopping switched off) asks for are free and cannot change the result.
template <template <typename> class Algorithm>
void expect_same_medoids_with_patience(std::size_t k) {
    // 400 samples around five centres, from a fixed seed
    auto data = std::vector<dType>{};
    {
        auto rng   = std::mt19937{5};
        auto noise = std::normal_distribution<dType>{0.0f, 1.0f};
        for (std::size_t sample = 0; sample < 400; ++sample) {
            for (std::size_t feature = 0; feature < 3; ++feature) {
                data.push_back(static_cast<dType>((sample % 5) * 4 + feature) + noise(rng));
            }
        }
    }
    const auto n_features = std::size_t{3};

    auto initial_medoids = std::vector<std::size_t>{};
    for (std::size_t medoid_index = 0; medoid_index < k; ++medoid_index) {
        initial_medoids.push_back(medoid_index);
    }
    const auto fit_with = [&](const typename ffcl::KMedoids<dType>::Options& options) {
        auto kmedoids = ffcl::KMedoids<dType>(k, initial_medoids);
        kmedoids.set_options(options);
        return kmedoids.template fit<Algorithm>(ffcl::make_samples_view(data, n_features));
    };
    using Options        = typename ffcl::KMedoids<dType>::Options;
    const auto reference = fit_with(Options().max_iter(100));

    EXPECT_EQ(reference, fit_with(Options().max_iter(100).patience(3)));
    EXPECT_EQ(reference, fit_with(Options().max_iter(100).early_stopping(false)));
}

TEST(KMedoidsTest, FasterPAMPatienceDoesNotChangeTheResult) {
    expect_same_medoids_with_patience<ffcl::FasterPAM>(5);
}

TEST(KMedoidsTest, FasterMSCPatienceDoesNotChangeTheResult) {
    expect_same_medoids_with_patience<ffcl::FasterMSC>(2);
    expect_same_medoids_with_patience<ffcl::FasterMSC>(5);
}

// FasterMSC with two medoids stores the distances by medoid position and starts from the silhouette
// loss (the sum of nearest-over-second-nearest ratios), not from the total deviation. The first
// comparison after a swap is between two silhouette losses, so the starting value has to be one too.
TEST(KMedoidsTest, FasterMSCTwoMedoidsStartFromTheSilhouetteLoss) {
    auto&      data       = Fixture::two_blobs();
    const auto n_features = std::size_t{2};

    // one medoid per square
    const auto medoids = std::vector<std::size_t>{0, 4};

    const auto samples = ffcl::make_samples_view(data, n_features);

    auto msc = ffcl::FasterMSC<std::remove_cvref_t<decltype(samples)>>(samples, medoids);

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

        const auto indices = algorithm == 0 ? kmedoids.fit<ffcl::FasterPAM>(ffcl::make_samples_view(data, n_features))
                                            : kmedoids.fit<ffcl::FasterMSC>(ffcl::make_samples_view(data, n_features));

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

    const auto samples = ffcl::make_samples_view(data, n_features);
    const auto matrix  = ffcl::datastruct::PairwiseDistanceMatrix(samples);

    const auto n_samples = data.size() / n_features;

    for (std::size_t i = 0; i < n_samples; ++i) {
        for (std::size_t j = 0; j < i; ++j) {
            const auto expected =
                ffcl::common::math::heuristics::euclidean_distance(ffcl::row(samples, i), ffcl::row(samples, j));

            EXPECT_NEAR(matrix(i, j), expected, 1e-5f) << "pair (" << i << ", " << j << ")";
            EXPECT_NEAR(matrix(j, i), expected, 1e-5f) << "pair (" << j << ", " << i << ")";
        }
    }
}

// A compile-time feature count (and sample count) only changes which distance kernel is selected, not the
// arithmetic, so a fit from fixed starting medoids picks the same medoids whatever extents the samples view
// has, with and without the precomputed matrix. Five medoids take the general (more than two) code paths.
template <template <typename> class Algorithm, bool PrecomputePairwiseDistanceMatrix>
void expect_identical_medoids_for_every_extent() {
    constexpr std::size_t kNSamples  = 300;
    constexpr std::size_t kNFeatures = 3;

    using KMedoidsType = ffcl::KMedoids<dType, PrecomputePairwiseDistanceMatrix>;

    auto data = Fixture::uniform_samples(kNSamples, kNFeatures, -5.0F, 5.0F);

    const auto initial_medoids = std::vector<std::size_t>{0, 1, 2, 3, 4};

    struct Result {
        std::vector<std::size_t> medoids;
        std::vector<std::size_t> predictions;
        std::vector<dType>       distances;
    };

    const auto fit = [&](const auto& samples) {
        auto kmedoids = KMedoidsType(initial_medoids.size(), initial_medoids);
        kmedoids.set_options(typename KMedoidsType::Options().max_iter(100));

        auto result        = Result{};
        result.medoids     = kmedoids.template fit<Algorithm>(samples);
        result.predictions = kmedoids.predict(samples);
        result.distances   = kmedoids.forward(samples);
        return result;
    };
    const auto dynamic_both    = fit(ffcl::make_samples_view(data, kNFeatures));
    const auto static_features = fit(ffcl::make_samples_view<kNFeatures>(data));
    const auto static_both     = fit(ffcl::make_samples_view<kNSamples, kNFeatures>(data));

    EXPECT_EQ(dynamic_both.medoids, static_features.medoids);
    EXPECT_EQ(dynamic_both.medoids, static_both.medoids);
    EXPECT_EQ(dynamic_both.predictions, static_features.predictions);
    EXPECT_EQ(dynamic_both.predictions, static_both.predictions);
    EXPECT_EQ(dynamic_both.distances, static_features.distances);
    EXPECT_EQ(dynamic_both.distances, static_both.distances);
}

TEST(KMedoidsTest, FasterPAMGivesIdenticalMedoidsForEveryExtent) {
    expect_identical_medoids_for_every_extent<ffcl::FasterPAM, true>();
    expect_identical_medoids_for_every_extent<ffcl::FasterPAM, false>();
}

TEST(KMedoidsTest, FasterMSCGivesIdenticalMedoidsForEveryExtent) {
    expect_identical_medoids_for_every_extent<ffcl::FasterMSC, true>();
    expect_identical_medoids_for_every_extent<ffcl::FasterMSC, false>();
}

TEST(KMedoidsTest, ZeroMedoidsAreRejected) {
    auto&      data       = Fixture::two_blobs();
    const auto n_features = std::size_t{2};

    auto kmedoids = ffcl::KMedoids<dType>(0);
    EXPECT_THROW(kmedoids.fit(ffcl::make_samples_view(data, n_features)), std::invalid_argument);
}

TEST(KMedoidsTest, ZeroRestartsAreRejected) {
    auto&      data       = Fixture::two_blobs();
    const auto n_features = std::size_t{2};

    auto kmedoids = ffcl::KMedoids<dType>(2);
    kmedoids.set_options(typename ffcl::KMedoids<dType>::Options().n_init(0));
    EXPECT_THROW(kmedoids.fit(ffcl::make_samples_view(data, n_features)), std::invalid_argument);
}

TEST(KMedoidsTest, InitialMedoidsOutOfRangeAreRejected) {
    auto&      data       = Fixture::two_blobs();
    const auto n_features = std::size_t{2};

    auto kmedoids = ffcl::KMedoids<dType>(2, std::vector<std::size_t>{0, 99});
    EXPECT_THROW(kmedoids.fit(ffcl::make_samples_view(data, n_features)), std::invalid_argument);
}

TEST(KMedoidsTest, DuplicateInitialMedoidsAreRejected) {
    auto&      data       = Fixture::two_blobs();
    const auto n_features = std::size_t{2};

    auto kmedoids = ffcl::KMedoids<dType>(2, std::vector<std::size_t>{1, 1});
    EXPECT_THROW(kmedoids.fit(ffcl::make_samples_view(data, n_features)), std::invalid_argument);
}

TEST(KMedoidsTest, WrongInitialMedoidCountIsRejected) {
    auto&      data       = Fixture::two_blobs();
    const auto n_features = std::size_t{2};

    auto kmedoids = ffcl::KMedoids<dType>(2, std::vector<std::size_t>{0});
    EXPECT_THROW(kmedoids.fit(ffcl::make_samples_view(data, n_features)), std::invalid_argument);
}

TEST(KMedoidsTest, ZeroIterationsReturnsTheInitialMedoids) {
    auto&      data       = Fixture::two_blobs();
    const auto n_features = std::size_t{2};

    const auto initial_medoids = std::vector<std::size_t>{0, 4};
    auto       kmedoids        = ffcl::KMedoids<dType>(2, initial_medoids);
    kmedoids.set_options(typename ffcl::KMedoids<dType>::Options().max_iter(0));

    EXPECT_EQ(kmedoids.fit(ffcl::make_samples_view(data, n_features)), initial_medoids);
}

// One medoid has no second-nearest distance, so the general swap formula overflowed and never moved. The
// medoid now goes to the sample with the least total distance.
TEST(KMedoidsTest, FasterPAMMovesASingleMedoidToTheLeastTotalDistance) {
    const auto data       = std::vector<dType>{0.0f, 1.0f, 2.0f, 10.0f};
    const auto n_features = std::size_t{1};
    const auto samples    = ffcl::make_samples_view(data, n_features);

    const auto run = [&]<bool Precompute>() {
        auto       kmedoids = ffcl::KMedoids<dType, Precompute>(1, std::vector<std::size_t>{0});
        const auto medoids  = kmedoids.template fit<ffcl::FasterPAM>(samples);

        ASSERT_EQ(medoids.size(), 1u);
        // total distances: 0 -> 13, 1 -> 11, 2 -> 11, 10 -> 27; the tie goes to the lower index
        EXPECT_EQ(medoids[0], 1u);
    };
    run.template operator()<true>();
    run.template operator()<false>();
}

// The medoid silhouette is undefined for one medoid, so FasterMSC keeps the start instead of running a swap
// formula built on a second-nearest distance that does not exist.
TEST(KMedoidsTest, FasterMSCKeepsASingleMedoidStart) {
    const auto data       = std::vector<dType>{0.0f, 1.0f, 2.0f, 10.0f};
    const auto n_features = std::size_t{1};
    const auto samples    = ffcl::make_samples_view(data, n_features);

    auto       kmedoids = ffcl::KMedoids<dType>(1, std::vector<std::size_t>{0});
    const auto medoids  = kmedoids.fit<ffcl::FasterMSC>(samples);

    ASSERT_EQ(medoids.size(), 1u);
    EXPECT_EQ(medoids[0], 0u);
}

// Above two medoids the initial loss used to be the total deviation while every swap reported the silhouette
// loss, so a restart was ranked on two different scales. The initial value is the silhouette loss now.
TEST(KMedoidsTest, FasterMSCAboveTwoMedoidsStartsFromTheSilhouetteLoss) {
    auto&      data       = Fixture::two_blobs();
    const auto n_features = std::size_t{2};
    const auto medoids    = std::vector<std::size_t>{0, 1, 4};

    const auto samples = ffcl::make_samples_view(data, n_features);
    auto       msc     = ffcl::FasterMSC<std::remove_cvref_t<decltype(samples)>>(samples, medoids);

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

}  // namespace
