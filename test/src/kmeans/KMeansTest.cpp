#include <gtest/gtest.h>

#include "ffcl/kmeans/KMeans.hpp"
#include "ffcl/kmeans/KMeansPlusPlus.hpp"
#include "ffcl/kmeans/KMeansUtils.hpp"

#include "base_fixtures/ClusteringFixtures.hpp"

#include "ffcl/common/Views.hpp"

#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <tuple>
#include <vector>

#if defined(_OPENMP) && defined(THREADS_ENABLED) && THREADS_ENABLED == true
#include <omp.h>
#endif

namespace {

using dType = float;

namespace Fixture = ffcl::fixtures;

// With two centres and two well separated squares, the converged centroids are the centre of each
// square for a good initialisation. A single random k-means++ start can put both centres in the same
// square and then converges to a local optimum, which is a property of the algorithm and not of the
// implementation, so the test asks for several restarts and keeps the best one.
TEST(KMeansTest, ConvergesToTheTwoSquareCentres) {
    auto&      data       = Fixture::two_blobs();
    const auto n_features = std::size_t{2};

    auto kmeans = ffcl::KMeans<dType>(2);
    kmeans.set_options(typename ffcl::KMeans<dType>::Options().n_init(10));

    const auto centroids = kmeans.fit(ffcl::make_samples_view(data, n_features));

    ASSERT_EQ(centroids.size(), 4u);  // 2 centroids * 2 features

    // the two centroids are {0.375, 0.375} and {9.375, 9.375} in some order
    auto sorted_centroids = centroids;
    auto as_pairs         = std::vector<std::pair<dType, dType>>{};

    for (std::size_t i = 0; i + 1 < sorted_centroids.size(); i += 2) {
        as_pairs.emplace_back(sorted_centroids[i], sorted_centroids[i + 1]);
    }
    std::sort(as_pairs.begin(), as_pairs.end());

    EXPECT_NEAR(as_pairs[0].first, 0.375f, 1e-4f);
    EXPECT_NEAR(as_pairs[0].second, 0.375f, 1e-4f);
    EXPECT_NEAR(as_pairs[1].first, 9.375f, 1e-4f);
    EXPECT_NEAR(as_pairs[1].second, 9.375f, 1e-4f);
}

TEST(KMeansTest, PredictAssignsEachSquareToOneCluster) {
    auto&      data       = Fixture::two_blobs();
    const auto n_features = std::size_t{2};

    auto kmeans = ffcl::KMeans<dType>(2);
    kmeans.set_options(typename ffcl::KMeans<dType>::Options().n_init(10));
    kmeans.fit(ffcl::make_samples_view(data, n_features));

    const auto predictions = kmeans.predict(ffcl::make_samples_view(data, n_features));

    ASSERT_EQ(predictions.size(), 8u);
    EXPECT_EQ(Fixture::count_clusters(predictions, static_cast<std::size_t>(-1)), 2u);

    EXPECT_EQ(predictions[0], predictions[1]);
    EXPECT_EQ(predictions[0], predictions[3]);
    EXPECT_EQ(predictions[4], predictions[5]);
    EXPECT_NE(predictions[0], predictions[4]);
}

// Lloyd and Hamerly must reach both square centres from *every* pair of starting samples, not just from a
// lucky random start. This is the test that used to fail about three times in three hundred runs: with
// ties ranked as "second distinct distance" and a k-means++ that weighted by distance instead of squared
// distance, some starts stopped with both centroids in one square.
template <template <typename> class Algorithm>
void expect_both_square_centres_from_every_start() {
    auto&      data       = Fixture::two_blobs();
    const auto n_features = std::size_t{2};
    const auto n_samples  = data.size() / n_features;

    for (std::size_t first = 0; first < n_samples; ++first) {
        for (std::size_t second = first + 1; second < n_samples; ++second) {
            const auto initial_centroids = std::vector<dType>{data[first * n_features],
                                                              data[first * n_features + 1],
                                                              data[second * n_features],
                                                              data[second * n_features + 1]};

            auto       kmeans    = ffcl::KMeans<dType>(2, initial_centroids);
            const auto centroids = kmeans.fit<Algorithm>(ffcl::make_samples_view(data, n_features));

            ASSERT_EQ(centroids.size(), 4u);

            // one centroid at the centre of each square, in some order
            auto centres =
                std::vector<std::pair<dType, dType>>{{centroids[0], centroids[1]}, {centroids[2], centroids[3]}};
            std::sort(centres.begin(), centres.end());

            EXPECT_NEAR(centres[0].first, 0.375f, 1e-3f) << "start " << first << "," << second;
            EXPECT_NEAR(centres[0].second, 0.375f, 1e-3f) << "start " << first << "," << second;
            EXPECT_NEAR(centres[1].first, 9.375f, 1e-3f) << "start " << first << "," << second;
            EXPECT_NEAR(centres[1].second, 9.375f, 1e-3f) << "start " << first << "," << second;
        }
    }
}

TEST(KMeansTest, LloydReachesBothSquareCentresFromEveryStart) {
    expect_both_square_centres_from_every_start<ffcl::Lloyd>();
}

TEST(KMeansTest, HamerlyReachesBothSquareCentresFromEveryStart) {
    expect_both_square_centres_from_every_start<ffcl::Hamerly>();
}

// k-means++ draws the next centroid with probability proportional to the squared distance to the nearest
// centroid already chosen. Two squares whose four points coincide make that checkable: every sample of
// the square the first centroid fell in is at distance zero, so the second centroid can only come from the
// other square. With plain distances the draw was biased and repeated a square.
TEST(KMeansTest, KMeansPlusPlusNeverDrawsTheSameSquareTwice) {
    const auto n_features = std::size_t{2};

    auto data = std::vector<dType>{};
    for (std::size_t repetition = 0; repetition < 4; ++repetition) {
        data.insert(data.end(), {0.0f, 0.0f});
    }
    for (std::size_t repetition = 0; repetition < 4; ++repetition) {
        data.insert(data.end(), {9.0f, 9.0f});
    }

    for (std::size_t draw = 0; draw < 200; ++draw) {
        const auto centroids =
            ffcl::kmeansplusplus::make_centroids(ffcl::make_samples_view(data, n_features), /*n_centroids=*/2);

        ASSERT_EQ(centroids.size(), 4u);

        // the two centroids have to come from different squares
        const auto first_in_square_0  = centroids[0] < 1.0f;
        const auto second_in_square_0 = centroids[2] < 1.0f;

        EXPECT_NE(first_in_square_0, second_in_square_0) << "draw " << draw << " put both centroids in the same square";
    }
}

// A zero weight is a sample already chosen as a centroid: it must never be drawn, including the last
// index, which a draw left at the very top of the range by rounding used to fall back to.
TEST(KMeansTest, WeightedDrawNeverReturnsAZeroWeight) {
    const auto weights = std::vector<dType>{0.0f, 2.0f, 0.0f, 1.0f, 0.0f, 0.0f};

    for (std::size_t draw = 0; draw < 20000; ++draw) {
        const auto index = ffcl::kmeansplusplus::draw_weighted_index(weights);

        ASSERT_TRUE(index == 1 || index == 3) << "drew index " << index;
    }
}

// No weights at all is a caller error, not a draw of the last index.
TEST(KMeansTest, WeightedDrawRejectsEmptyWeights) {
    EXPECT_THROW(ffcl::kmeansplusplus::draw_weighted_index(std::vector<dType>{}), std::invalid_argument);
}

// The running sum is kept in double, so a total that overflows a float still draws proportionally instead
// of falling through to the last index.
TEST(KMeansTest, WeightedDrawSurvivesATotalBeyondFloat) {
    auto weights   = std::vector<dType>(10, 1.0e38f);
    weights.back() = 0.0f;

    for (std::size_t draw = 0; draw < 2000; ++draw) {
        EXPECT_LT(ffcl::kmeansplusplus::draw_weighted_index(weights), weights.size() - 1);
    }
}

// Proportionality holds over many small weights, where a float running sum drifts away from the total.
TEST(KMeansTest, WeightedDrawIsProportionalOverManyWeights) {
    auto weights   = std::vector<dType>(200000, 1.0e-3f);
    weights.back() = 200.0f;  // as heavy as all the others together

    std::size_t       last    = 0;
    const std::size_t n_draws = 4000;

    for (std::size_t draw = 0; draw < n_draws; ++draw) {
        last += ffcl::kmeansplusplus::draw_weighted_index(weights) == weights.size() - 1;
    }
    // expected half of the draws; 4000 draws put five standard deviations at about +-160
    EXPECT_NEAR(static_cast<double>(last), n_draws / 2.0, 200.0);
}

// Lloyd and Hamerly must agree on this fixture: it is the property that the fast variant relies on.
TEST(KMeansTest, LloydAndHamerlyAgree) {
    auto&      data       = Fixture::two_blobs();
    const auto n_features = std::size_t{2};

    auto lloyd = ffcl::KMeans<dType>(2);
    lloyd.fit<ffcl::Lloyd>(ffcl::make_samples_view(data, n_features));
    const auto lloyd_predictions = lloyd.predict(ffcl::make_samples_view(data, n_features));

    auto hamerly = ffcl::KMeans<dType>(2);
    hamerly.fit<ffcl::Hamerly>(ffcl::make_samples_view(data, n_features));
    const auto hamerly_predictions = hamerly.predict(ffcl::make_samples_view(data, n_features));

    ASSERT_EQ(lloyd_predictions.size(), hamerly_predictions.size());

    // cluster labels are arbitrary, so the two algorithms must agree on the partition rather than on
    // the label values: two samples share a cluster in one result iff they share it in the other
    for (std::size_t i = 0; i < lloyd_predictions.size(); ++i) {
        for (std::size_t j = 0; j < lloyd_predictions.size(); ++j) {
            const auto same_group_lloyd   = lloyd_predictions[i] == lloyd_predictions[j];
            const auto same_group_hamerly = hamerly_predictions[i] == hamerly_predictions[j];

            EXPECT_EQ(same_group_lloyd, same_group_hamerly) << "samples " << i << " and " << j;
        }
    }
}

// The per-thread accumulators are merged in a fixed chunk order, so the result must not depend on how
// many threads ran the assignment pass. This is what makes an exact-convergence run terminate: with a
// completion-order reduction the floating point sums would drift between iterations.
TEST(KMeansTest, ResultDoesNotDependOnTheThreadCount) {
    auto&      data       = Fixture::two_blobs();
    const auto n_features = std::size_t{2};

    // a fixed initialisation, so the two runs differ only in the thread count
    const auto initial_centroids = std::vector<dType>{0.0f, 0.0f, 9.0f, 9.0f};

    const auto fit_with_threads = [&]([[maybe_unused]] int n_threads) {
        auto kmeans = ffcl::KMeans<dType>(2, initial_centroids);
        kmeans.set_options(typename ffcl::KMeans<dType>::Options().max_iter(100).tolerance(0.0f).patience(1));

#if defined(_OPENMP) && defined(THREADS_ENABLED) && THREADS_ENABLED == true
        const auto previous_threads = omp_get_max_threads();
        omp_set_num_threads(n_threads);
#endif
        const auto centroids = kmeans.fit(ffcl::make_samples_view(data, n_features));
#if defined(_OPENMP) && defined(THREADS_ENABLED) && THREADS_ENABLED == true
        omp_set_num_threads(previous_threads);
#endif
        return centroids;
    };

    const auto one_thread  = fit_with_threads(1);
    const auto many_thread = fit_with_threads(4);

    ASSERT_EQ(one_thread.size(), many_thread.size());
    for (std::size_t index = 0; index < one_thread.size(); ++index) {
        EXPECT_EQ(one_thread[index], many_thread[index]) << "centroid feature " << index;
    }
}

// A compile-time feature count (and sample count) only changes which distance kernel is selected, not the
// arithmetic, so a fit from fixed starting centroids gives the same centroids, bit for bit, whatever extents
// the samples view has.
template <template <typename> class Algorithm>
void expect_identical_centroids_for_every_extent() {
    constexpr std::size_t kNSamples  = 600;
    constexpr std::size_t kNFeatures = 3;

    auto data = Fixture::uniform_samples(kNSamples, kNFeatures, -5.0F, 5.0F);

    // the first four samples as the starting centroids
    const auto initial_centroids = std::vector<dType>(data.begin(), data.begin() + 4 * kNFeatures);

    struct Result {
        std::vector<dType>       centroids;
        std::vector<std::size_t> predictions;
        std::vector<dType>       distances;
    };

    const auto fit = [&](const auto& samples) {
        auto kmeans = ffcl::KMeans<dType>(4, initial_centroids);
        kmeans.set_options(typename ffcl::KMeans<dType>::Options().max_iter(100).tolerance(0.0f));

        auto result        = Result{};
        result.centroids   = kmeans.template fit<Algorithm>(samples);
        result.predictions = kmeans.predict(samples);
        result.distances   = kmeans.forward(samples);
        return result;
    };
    const auto dynamic_both    = fit(ffcl::make_samples_view(data, kNFeatures));
    const auto static_features = fit(ffcl::make_samples_view<kNFeatures>(data));
    const auto static_both     = fit(ffcl::make_samples_view<kNSamples, kNFeatures>(data));

    static_assert(ffcl::static_n_features_v<decltype(ffcl::make_samples_view<kNFeatures>(data))> == kNFeatures);

    EXPECT_EQ(dynamic_both.centroids, static_features.centroids);
    EXPECT_EQ(dynamic_both.centroids, static_both.centroids);
    EXPECT_EQ(dynamic_both.predictions, static_features.predictions);
    EXPECT_EQ(dynamic_both.predictions, static_both.predictions);
    EXPECT_EQ(dynamic_both.distances, static_features.distances);
    EXPECT_EQ(dynamic_both.distances, static_both.distances);
}

TEST(KMeansTest, LloydGivesIdenticalCentroidsForEveryExtent) {
    expect_identical_centroids_for_every_extent<ffcl::Lloyd>();
}

TEST(KMeansTest, HamerlyGivesIdenticalCentroidsForEveryExtent) {
    expect_identical_centroids_for_every_extent<ffcl::Hamerly>();
}

// A fit with nothing to fit is a caller error, not an empty result.
TEST(KMeansTest, ZeroCentroidsAreRejected) {
    auto&      data       = Fixture::two_blobs();
    const auto n_features = std::size_t{2};

    auto kmeans = ffcl::KMeans<dType>(0);
    EXPECT_THROW(kmeans.fit(ffcl::make_samples_view(data, n_features)), std::invalid_argument);
}

// The k-means++ initializer returns one sample even for zero centroids, so with the default initializer the
// "initializer must return n_centroids * n_features values" check throws too, and ZeroCentroidsAreRejected
// passes with the n_centroids == 0 guard removed. An initializer that honours the request (zero values for
// zero centroids) passes that size check, so only the n_centroids == 0 guard refuses the fit.
TEST(KMeansTest, ZeroCentroidsAreRejectedWhateverTheInitializer) {
    auto&                 data       = Fixture::two_blobs();
    constexpr std::size_t n_features = 2;
    const auto            samples    = ffcl::make_samples_view(data, n_features);

    const auto exact_initializer = [](const auto&, std::size_t n_centroids) {
        return std::vector<dType>(n_centroids * n_features, dType{0});
    };
    auto kmeans = ffcl::KMeans<dType>(0);
    EXPECT_THROW(kmeans.fit(samples, exact_initializer), std::invalid_argument);
}

TEST(KMeansTest, ZeroRestartsAreRejected) {
    auto&      data       = Fixture::two_blobs();
    const auto n_features = std::size_t{2};

    auto kmeans = ffcl::KMeans<dType>(2);
    kmeans.set_options(typename ffcl::KMeans<dType>::Options().n_init(0));
    EXPECT_THROW(kmeans.fit(ffcl::make_samples_view(data, n_features)), std::invalid_argument);
}

// A dynamic-extent view may have zero features; dividing the centroids buffer into rows of zero features used to
// divide by zero.
TEST(KMeansTest, ZeroFeaturesAreRejected) {
    auto       buffer  = std::vector<dType>(1);
    const auto samples = ffcl::SamplesView<const dType>(buffer.data(), 5, 0);

    auto lloyd = ffcl::KMeans<dType>(2);
    EXPECT_THROW(lloyd.fit<ffcl::Lloyd>(samples), std::invalid_argument);

    auto hamerly = ffcl::KMeans<dType>(2);
    EXPECT_THROW(hamerly.fit<ffcl::Hamerly>(samples), std::invalid_argument);
}

// The initial centroids are a flat n_centroids * n_features buffer; a short or long one used to be read past its
// end.
TEST(KMeansTest, WrongSizeInitialCentroidsAreRejected) {
    auto&      data       = Fixture::two_blobs();
    const auto n_features = std::size_t{2};

    auto kmeans = ffcl::KMeans<dType>(2, std::vector<dType>{0.0f, 0.0f, 1.0f});
    EXPECT_THROW(kmeans.fit(ffcl::make_samples_view(data, n_features)), std::invalid_argument);
}

// Every restart starts from n_centroids * n_features values. An initializer returning another count used to have
// its output fitted and returned as the centroids.
TEST(KMeansTest, WrongSizeInitializerOutputIsRejected) {
    auto&      data       = Fixture::two_blobs();
    const auto n_features = std::size_t{2};
    const auto samples    = ffcl::make_samples_view(data, n_features);

    const auto three_values = [](const auto&, std::size_t) { return std::vector<dType>{0.0f, 0.0f, 9.0f}; };

    auto lloyd = ffcl::KMeans<dType>(2);
    EXPECT_THROW(lloyd.fit<ffcl::Lloyd>(samples, three_values), std::invalid_argument);

    auto hamerly = ffcl::KMeans<dType>(2);
    EXPECT_THROW(hamerly.fit<ffcl::Hamerly>(samples, three_values), std::invalid_argument);

    // the uniform draw picks distinct samples, so it cannot return more centroids than there are samples
    const auto few_data = std::vector<dType>{0.0f, 0.0f, 1.0f, 1.0f, 2.0f, 2.0f};
    auto       too_many = ffcl::KMeans<dType>(5);
    EXPECT_THROW(too_many.fit(ffcl::make_samples_view(few_data, n_features),
                              [](const auto& view, std::size_t n_centroids) {
                                  return ffcl::common::math::random::init_uniform(view, n_centroids);
                              }),
                 std::invalid_argument);
}

// The centroids are read as rows of the new samples' feature count. Another count used to reshape them silently:
// 2 centroids of 3 features read as 3 centroids of 2, or as 1 of 4 (or 6).
TEST(KMeansTest, PredictAndForwardRejectAnotherFeatureCount) {
    const auto data = std::vector<dType>{
        // clang-format off
        0.0f, 0.0f, 0.0f,  0.1f, 0.0f, 0.0f,  0.0f, 0.1f, 0.0f,
        9.0f, 9.0f, 9.0f,  9.1f, 9.0f, 9.0f,  9.0f, 9.1f, 9.0f,
        // clang-format on
    };
    auto kmeans = ffcl::KMeans<dType>(2, std::vector<dType>{0.0f, 0.0f, 0.0f, 9.0f, 9.0f, 9.0f});

    // unfitted: the given centroids are taken as they are
    EXPECT_THROW(kmeans.predict(ffcl::make_samples_view(data, 2)), std::invalid_argument);
    EXPECT_EQ(kmeans.predict(ffcl::make_samples_view(data, 3)), (std::vector<std::size_t>{0, 0, 0, 1, 1, 1}));

    kmeans.fit(ffcl::make_samples_view(data, 3));

    for (const std::size_t n_features : {std::size_t{1}, std::size_t{2}, std::size_t{6}}) {
        const auto samples = ffcl::make_samples_view(data, n_features);
        EXPECT_THROW(kmeans.predict(samples), std::invalid_argument);
        EXPECT_THROW(kmeans.forward(samples), std::invalid_argument);
    }
    const auto four_features = std::vector<dType>{0.0f, 0.0f, 0.0f, 0.0f, 9.0f, 9.0f, 9.0f, 9.0f};
    EXPECT_THROW(kmeans.predict(ffcl::make_samples_view<4>(four_features)), std::invalid_argument);
    EXPECT_THROW(kmeans.forward(ffcl::make_samples_view<4>(four_features)), std::invalid_argument);

    const auto no_features = ffcl::SamplesView<const dType>(data.data(), 5, 0);
    EXPECT_THROW(kmeans.predict(no_features), std::invalid_argument);
    EXPECT_THROW(kmeans.forward(no_features), std::invalid_argument);

    EXPECT_EQ(kmeans.predict(ffcl::make_samples_view(data, 3)), (std::vector<std::size_t>{0, 0, 0, 1, 1, 1}));
    EXPECT_EQ(kmeans.forward(ffcl::make_samples_view(data, 3)).size(), 6u);
}

// A non-finite starting centroid makes every distance to it NaN, so the assignment would be arbitrary.
TEST(KMeansTest, NonFiniteInitialCentroidsAreRejected) {
#if FFCL_VALIDATE_INPUT == 1
    auto&      data       = Fixture::two_blobs();
    const auto n_features = std::size_t{2};

    for (const auto bad : {std::numeric_limits<dType>::quiet_NaN(), std::numeric_limits<dType>::infinity()}) {
        auto kmeans = ffcl::KMeans<dType>(2, std::vector<dType>{0.0f, 0.0f, bad, 9.0f});
        EXPECT_THROW(kmeans.fit(ffcl::make_samples_view(data, n_features)), std::invalid_argument);
    }
#else
    GTEST_SKIP() << "FFCL_VALIDATE_INPUT is off";
#endif
}

// No iteration runs, so the initial centroids are the result. Before, the restart driver returned a default
// constructed, empty state.
TEST(KMeansTest, ZeroIterationsReturnsTheInitialCentroids) {
    auto&      data       = Fixture::two_blobs();
    const auto n_features = std::size_t{2};

    const auto initial_centroids = std::vector<dType>{0.0f, 0.0f, 9.0f, 9.0f};
    auto       kmeans            = ffcl::KMeans<dType>(2, initial_centroids);
    kmeans.set_options(typename ffcl::KMeans<dType>::Options().max_iter(0));

    EXPECT_EQ(kmeans.fit(ffcl::make_samples_view(data, n_features)), initial_centroids);
}

// On exact ties Hamerly used to keep the current centroid while Lloyd takes the lowest index. Every pair of
// samples as the start of a one-dimensional fit has to converge to the same centroids.
TEST(KMeansTest, HamerlyBreaksTiesLikeLloyd) {
    const auto data       = std::vector<dType>{0.0f, 1.0f, 2.0f, 3.0f};
    const auto n_features = std::size_t{1};
    const auto samples    = ffcl::make_samples_view(data, n_features);

    for (std::size_t first = 0; first < data.size(); ++first) {
        for (std::size_t second = first + 1; second < data.size(); ++second) {
            const auto initial_centroids = std::vector<dType>{data[first], data[second]};

            auto lloyd = ffcl::KMeans<dType>(2, initial_centroids);
            lloyd.set_options(typename ffcl::KMeans<dType>::Options().max_iter(100).tolerance(0.0f));
            const auto lloyd_centroids = lloyd.fit<ffcl::Lloyd>(samples);

            auto hamerly = ffcl::KMeans<dType>(2, initial_centroids);
            hamerly.set_options(typename ffcl::KMeans<dType>::Options().max_iter(100).tolerance(0.0f));
            const auto hamerly_centroids = hamerly.fit<ffcl::Hamerly>(samples);

            EXPECT_EQ(lloyd_centroids, hamerly_centroids) << "start " << first << "," << second;
            EXPECT_EQ(lloyd.predict(samples), hamerly.predict(samples)) << "start " << first << "," << second;
        }
    }
}

// The two objectives of one assignment, against their definition: the inertia is the sum of the squared
// distances to the assigned centroid, the total deviation the sum of the distances themselves.
TEST(KMeansTest, InertiaAndTotalDeviationAreTheSumsOfSquaredAndUnsquaredDistances) {
    const auto data       = std::vector<dType>{0.0f, 1.0f, 4.0f, 8.0f};
    const auto n_features = std::size_t{1};
    const auto samples    = ffcl::make_samples_view(data, n_features);
    // 0 and 1 are assigned to 0.5, 4 and 8 to 6
    const auto centroids = std::vector<dType>{0.5f, 6.0f};

    const auto expected_inertia         = 0.25f + 0.25f + 4.0f + 4.0f;
    const auto expected_total_deviation = 0.5f + 0.5f + 2.0f + 2.0f;

    const auto lloyd = ffcl::Lloyd(samples, centroids);
    EXPECT_NEAR(lloyd.inertia(), expected_inertia, 1e-5f);
    EXPECT_NEAR(lloyd.total_deviation(), expected_total_deviation, 1e-5f);

    const auto hamerly = ffcl::Hamerly(samples, centroids);
    EXPECT_NEAR(hamerly.inertia(), expected_inertia, 1e-5f);
    EXPECT_NEAR(hamerly.total_deviation(), expected_total_deviation, 1e-5f);
}

// The two local optima of this data disagree on the two objectives: {0, 1} / {4, 8} has the lower inertia (8.5
// against 8.667) but the higher total deviation (5 against 4.667). Restarts used to be ranked by the total
// deviation, so the worse optimum won. Restart 0 starts at {1, 8} and converges to {5/3, 8}; restart 1 starts at
// {0, 4} and converges to {0.5, 6}.
template <template <typename> class Algorithm>
void expect_the_lower_inertia_restart_to_win() {
    const auto data       = std::vector<dType>{0.0f, 1.0f, 4.0f, 8.0f};
    const auto n_features = std::size_t{1};
    const auto samples    = ffcl::make_samples_view(data, n_features);

    const auto starts = std::vector<std::vector<dType>>{{1.0f, 8.0f}, {0.0f, 4.0f}};
    auto       next   = std::size_t{0};

    auto kmeans = ffcl::KMeans<dType>(2);
    kmeans.set_options(typename ffcl::KMeans<dType>::Options().n_init(2).max_iter(100).tolerance(0.0f));

    const auto centroids = kmeans.fit<Algorithm>(samples, [&](const auto&, std::size_t) { return starts[next++]; });

    auto sorted = centroids;
    std::sort(sorted.begin(), sorted.end());
    ASSERT_EQ(sorted.size(), 2u);
    EXPECT_NEAR(sorted[0], 0.5f, 1e-5f);
    EXPECT_NEAR(sorted[1], 6.0f, 1e-5f);
}

TEST(KMeansTest, LloydRanksRestartsByInertia) {
    expect_the_lower_inertia_restart_to_win<ffcl::Lloyd>();
}

TEST(KMeansTest, HamerlyRanksRestartsByInertia) {
    expect_the_lower_inertia_restart_to_win<ffcl::Hamerly>();
}

// Every fit starts from the constructor's centroids, or from the initializer when there are none, never from the
// previous fit's result. The fitted centroids were kept as the start of the next fit: a refit of the same 16 values
// as four 4-feature samples after a fit on eight 2-feature samples threw ("the initial centroids must hold
// n_centroids * n_features values"), and a refit with max_iter(0) returned the previous fit's centroids instead of
// the constructor's.
TEST(KMeansTest, ARefitDoesNotStartFromThePreviousFit) {
    auto& data = Fixture::two_blobs();

    auto kmeans = ffcl::KMeans<dType>(2);
    EXPECT_EQ(kmeans.fit<ffcl::Lloyd>(ffcl::make_samples_view(data, 2)).size(), 4u);
    EXPECT_EQ(kmeans.fit<ffcl::Lloyd>(ffcl::make_samples_view(data, 4)).size(), 8u);
    EXPECT_EQ(kmeans.predict(ffcl::make_samples_view(data, 4)).size(), 4u);

    const auto start  = std::vector<dType>{0.0f, 0.0f, 1.0f, 0.0f};
    auto       seeded = ffcl::KMeans<dType>(2, start);
    EXPECT_NE(seeded.fit<ffcl::Lloyd>(ffcl::make_samples_view(data, 2)), start);

    seeded.set_options(typename ffcl::KMeans<dType>::Options().max_iter(0));
    EXPECT_EQ(seeded.fit<ffcl::Lloyd>(ffcl::make_samples_view(data, 2)), start);
}

// The initializer's centroids are a start like the constructor's and are held to the same contract: a NaN or
// infinite coordinate used to go into the restart unchecked and came back as a fitted centroid.
TEST(KMeansTest, NonFiniteInitializerOutputIsRejected) {
#if FFCL_VALIDATE_INPUT == 1
    auto&      data    = Fixture::two_blobs();
    const auto samples = ffcl::make_samples_view(data, 2);

    for (const auto bad : {std::numeric_limits<dType>::quiet_NaN(), std::numeric_limits<dType>::infinity()}) {
        const auto initializer = [bad](const auto&, std::size_t) { return std::vector<dType>{bad, 0.0f, 5.0f, 5.0f}; };

        auto lloyd = ffcl::KMeans<dType>(2);
        EXPECT_THROW(lloyd.fit<ffcl::Lloyd>(samples, initializer), std::invalid_argument);

        auto hamerly = ffcl::KMeans<dType>(2);
        EXPECT_THROW(hamerly.fit<ffcl::Hamerly>(samples, initializer), std::invalid_argument);
    }
    const auto finite = [](const auto&, std::size_t) { return std::vector<dType>{0.0f, 0.0f, 9.0f, 9.0f}; };
    auto       kmeans = ffcl::KMeans<dType>(2);
    EXPECT_EQ(kmeans.fit(samples, finite).size(), 4u);
#else
    GTEST_SKIP() << "FFCL_VALIDATE_INPUT is off";
#endif
}

// `Options::seed` seeds the engine every start of a fit is drawn from. With `max_iter(0)` a fit returns its best start,
// so the starts themselves are compared: the same seed draws the same ones, in a new instance or after
// `set_options`, and another seed draws others. The full fit is then the same too.
TEST(KMeansTest, ASeedReproducesTheStarts) {
    const auto data    = Fixture::uniform_samples(300, 2, 0.0F, 10.0F);
    const auto samples = ffcl::make_samples_view(data, 2);

    using OptionsType = typename ffcl::KMeans<dType>::Options;

    const auto fit_with = [&](const OptionsType& options) {
        auto kmeans = ffcl::KMeans<dType>(5, options);
        return kmeans.fit(samples);
    };
    const auto first = fit_with(OptionsType().n_init(3).max_iter(0).seed(7));
    ASSERT_EQ(first.size(), 10u);

    EXPECT_EQ(fit_with(OptionsType().n_init(3).max_iter(0).seed(7)), first);
    EXPECT_NE(fit_with(OptionsType().n_init(3).max_iter(0).seed(8)), first);

    // `set_options` copies the seed with the other fields
    auto kmeans = ffcl::KMeans<dType>(5);
    kmeans.set_options(OptionsType().n_init(3).max_iter(0).seed(7));
    EXPECT_EQ(kmeans.fit(samples), first);

    EXPECT_EQ(fit_with(OptionsType().n_init(3).seed(7)), fit_with(OptionsType().n_init(3).seed(7)));
}

// An initializer that takes an engine as its third argument draws from the fit's engine, so the seed reaches it.
TEST(KMeansTest, ASeedReachesAnInitializerThatTakesTheEngine) {
    const auto data    = Fixture::uniform_samples(300, 2, 0.0F, 10.0F);
    const auto samples = ffcl::make_samples_view(data, 2);

    const auto uniform_start =
        [](const auto& view, std::size_t n_centroids, ffcl::common::math::random::EngineType& engine) {
            return ffcl::common::math::random::init_uniform(view, n_centroids, engine);
        };
    const auto fit_with = [&](std::uint64_t seed) {
        auto kmeans = ffcl::KMeans<dType>(4, typename ffcl::KMeans<dType>::Options().n_init(2).max_iter(0).seed(seed));
        return kmeans.fit(samples, uniform_start);
    };
    const auto first = fit_with(11);

    EXPECT_EQ(fit_with(11), first);
    EXPECT_NE(fit_with(12), first);
}

}  // namespace
