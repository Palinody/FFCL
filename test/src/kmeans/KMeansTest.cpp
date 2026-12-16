#include <gtest/gtest.h>

#include "ffcl/kmeans/KMeans.hpp"
#include "ffcl/kmeans/KMeansUtils.hpp"

#include "base_fixtures/ClusteringFixtures.hpp"
#include "base_fixtures/OracleFixtures.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>

#include <cmath>
#include <cstddef>
#include <numeric>
#include <tuple>
#include <vector>

#if defined(_OPENMP) && defined(THREADS_ENABLED) && THREADS_ENABLED
#include <omp.h>
#include <random>
#include <tuple>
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

    const auto centroids = kmeans.fit(data.begin(), data.end(), n_features);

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
    kmeans.fit(data.begin(), data.end(), n_features);

    const auto predictions = kmeans.predict(data.begin(), data.end(), n_features);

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
            const auto centroids = kmeans.fit<Algorithm>(data.begin(), data.end(), n_features);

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
            ffcl::kmeansplusplus::make_centroids(data.begin(), data.end(), n_features, /*n_centroids=*/2);

        ASSERT_EQ(centroids.size(), 4u);

        // the two centroids have to come from different squares
        const auto first_in_square_0  = centroids[0] < 1.0f;
        const auto second_in_square_0 = centroids[2] < 1.0f;

        EXPECT_NE(first_in_square_0, second_in_square_0) << "draw " << draw << " put both centroids in the same square";
    }
}

// Lloyd and Hamerly must agree on this fixture: it is the property that the fast variant relies on.
TEST(KMeansTest, LloydAndHamerlyAgree) {
    auto&      data       = Fixture::two_blobs();
    const auto n_features = std::size_t{2};

    auto lloyd = ffcl::KMeans<dType>(2);
    lloyd.fit<ffcl::Lloyd>(data.begin(), data.end(), n_features);
    const auto lloyd_predictions = lloyd.predict(data.begin(), data.end(), n_features);

    auto hamerly = ffcl::KMeans<dType>(2);
    hamerly.fit<ffcl::Hamerly>(data.begin(), data.end(), n_features);
    const auto hamerly_predictions = hamerly.predict(data.begin(), data.end(), n_features);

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

    const auto fit_with_threads = [&](int n_threads) {
        auto kmeans = ffcl::KMeans<dType>(2, initial_centroids);
        kmeans.set_options(typename ffcl::KMeans<dType>::Options().max_iter(100).tolerance(0.0f).patience(1));

#if defined(_OPENMP) && defined(THREADS_ENABLED) && THREADS_ENABLED
        const auto previous_threads = omp_get_max_threads();
        omp_set_num_threads(n_threads);
#else
        ffcl::common::ignore_parameters(n_threads);
#endif
        const auto centroids = kmeans.fit(data.begin(), data.end(), n_features);
#if defined(_OPENMP) && defined(THREADS_ENABLED) && THREADS_ENABLED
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

// ------------------------------------------------------------------------------------------------
//  Against an independent Lloyd, and the options
// ------------------------------------------------------------------------------------------------

namespace Oracle = ffcl::oracle;

// One Lloyd iteration in double: assign every sample to its nearest centroid (the lowest index on a
// tie), then move every centroid with at least one sample to the mean of its samples.
template <typename T>
auto oracle_lloyd_step(const std::vector<T>& data, std::size_t n_features, const std::vector<double>& centroids)
    -> std::vector<double> {
    const auto n_samples   = data.size() / n_features;
    const auto n_centroids = centroids.size() / n_features;

    auto sums  = std::vector<double>(centroids.size(), 0.0);
    auto sizes = std::vector<std::size_t>(n_centroids, 0);

    for (std::size_t index = 0; index < n_samples; ++index) {
        auto best          = std::size_t{0};
        auto best_distance = std::numeric_limits<double>::infinity();

        for (std::size_t centroid = 0; centroid < n_centroids; ++centroid) {
            auto squared = 0.0;
            for (std::size_t feature = 0; feature < n_features; ++feature) {
                const auto difference = static_cast<double>(data[index * n_features + feature]) -
                                        centroids[centroid * n_features + feature];
                squared += difference * difference;
            }
            if (squared < best_distance) {
                best_distance = squared;
                best          = centroid;
            }
        }
        ++sizes[best];
        for (std::size_t feature = 0; feature < n_features; ++feature) {
            sums[best * n_features + feature] += static_cast<double>(data[index * n_features + feature]);
        }
    }
    auto next = centroids;
    for (std::size_t centroid = 0; centroid < n_centroids; ++centroid) {
        if (sizes[centroid] == 0) {
            continue;
        }
        for (std::size_t feature = 0; feature < n_features; ++feature) {
            next[centroid * n_features + feature] =
                sums[centroid * n_features + feature] / static_cast<double>(sizes[centroid]);
        }
    }
    return next;
}

template <typename T>
auto as_doubles(const std::vector<T>& values) -> std::vector<double> {
    return std::vector<double>(values.begin(), values.end());
}

// The first `k` samples of every `stride`-th one: a deterministic start of distinct samples.
template <typename T>
auto initial_centroids(const std::vector<T>& data, std::size_t n_features, std::size_t k, std::size_t stride)
    -> std::vector<T> {
    auto centroids = std::vector<T>{};
    for (std::size_t centroid = 0; centroid < k; ++centroid) {
        const auto first = data.begin() + static_cast<std::ptrdiff_t>(centroid * stride * n_features);
        centroids.insert(centroids.end(), first, first + static_cast<std::ptrdiff_t>(n_features));
    }
    return centroids;
}

// KMeans::Options declares a copy assignment but no copy constructor, so copying one is deprecated
// (-Wdeprecated-copy). The options are therefore built in place and passed by reference to set_options.
template <typename T>
auto make_options(std::size_t max_iter, T tolerance, std::size_t patience = 0, bool early_stopping = true)
    -> std::unique_ptr<typename ffcl::KMeans<T>::Options> {
    auto options = std::make_unique<typename ffcl::KMeans<T>::Options>();
    options->max_iter(max_iter).tolerance(tolerance).patience(patience).early_stopping(early_stopping);
    return options;
}

template <template <typename> class Algorithm, typename T>
auto fit_from(const std::vector<T>&                    data,
              std::size_t                              n_features,
              const std::vector<T>&                    start,
              const typename ffcl::KMeans<T>::Options& options) -> std::vector<T> {
    auto kmeans = ffcl::KMeans<T>(start.size() / n_features, start);
    kmeans.set_options(options);
    return kmeans.template fit<Algorithm>(data.begin(), data.end(), n_features);
}

template <typename T>
void expect_near_all(const std::vector<T>& actual, const std::vector<double>& expected, const std::string& context) {
    ASSERT_EQ(actual.size(), expected.size()) << context;
    for (std::size_t index = 0; index < actual.size(); ++index) {
        EXPECT_NEAR(static_cast<double>(actual[index]), expected[index], 1e-4 * (1.0 + std::abs(expected[index])))
            << context << ", coordinate " << index;
    }
}

// From the same start, Lloyd and Hamerly converge to the same fixed point as an independent Lloyd in
// double, and Hamerly (which only skips distance computations its bounds prove useless) assigns every
// sample to the same centroid as Lloyd.
template <typename T>
void expect_lloyd_and_hamerly_match_the_oracle() {
    for (const std::size_t n_features : {1u, 2u, 3u, 4u, 5u, 9u}) {
        auto data = Oracle::lattice_samples<T>(300, n_features, static_cast<std::uint32_t>(900 + n_features), 1024);

        for (const std::size_t k : {2u, 3u, 7u}) {
            const auto start   = initial_centroids(data, n_features, k, 13);
            const auto options = make_options<T>(1000, T{0});

            auto expected = as_doubles(start);
            for (std::size_t iteration = 0; iteration < 1000; ++iteration) {
                const auto next = oracle_lloyd_step(data, n_features, expected);
                if (next == expected) {
                    break;
                }
                expected = next;
            }
            const auto context = std::string{"features "} + std::to_string(n_features) + ", k " + std::to_string(k);

            auto lloyd   = ffcl::KMeans<T>(k, start);
            auto hamerly = ffcl::KMeans<T>(k, start);
            lloyd.set_options(*options);
            hamerly.set_options(*options);

            const auto lloyd_centroids   = lloyd.template fit<ffcl::Lloyd>(data.begin(), data.end(), n_features);
            const auto hamerly_centroids = hamerly.template fit<ffcl::Hamerly>(data.begin(), data.end(), n_features);

            expect_near_all(lloyd_centroids, expected, "Lloyd, " + context);
            expect_near_all(hamerly_centroids, expected, "Hamerly, " + context);

            EXPECT_EQ(lloyd.predict(data.begin(), data.end(), n_features),
                      hamerly.predict(data.begin(), data.end(), n_features))
                << context;
        }
    }
}

TEST(KMeansTest, LloydAndHamerlyMatchAnIndependentLloydForFloatFeatures) {
    expect_lloyd_and_hamerly_match_the_oracle<float>();
}

TEST(KMeansTest, LloydAndHamerlyMatchAnIndependentLloydForDoubleFeatures) {
    expect_lloyd_and_hamerly_match_the_oracle<double>();
}

// predict is the index of the nearest centroid, forward the distance to it.
TEST(KMeansTest, PredictAndForwardMatchTheNearestCentroid) {
    using T = double;

    for (const std::size_t n_features : {1u, 3u, 6u}) {
        auto data = Oracle::lattice_samples<T>(200, n_features, static_cast<std::uint32_t>(40 + n_features), 1024);
        const auto start     = initial_centroids(data, n_features, 4, 17);
        auto       kmeans    = ffcl::KMeans<T>(4, start);
        const auto centroids = kmeans.fit(data.begin(), data.end(), n_features);

        const auto labels    = kmeans.predict(data.begin(), data.end(), n_features);
        const auto distances = kmeans.forward(data.begin(), data.end(), n_features);

        ASSERT_EQ(labels.size(), 200u);
        ASSERT_EQ(distances.size(), 200u);

        for (std::size_t index = 0; index < 200; ++index) {
            auto best          = std::size_t{0};
            auto best_distance = std::numeric_limits<double>::infinity();
            for (std::size_t centroid = 0; centroid < 4; ++centroid) {
                auto squared = 0.0;
                for (std::size_t feature = 0; feature < n_features; ++feature) {
                    const auto difference =
                        data[index * n_features + feature] - centroids[centroid * n_features + feature];
                    squared += difference * difference;
                }
                if (squared < best_distance) {
                    best_distance = squared;
                    best          = centroid;
                }
            }
            EXPECT_EQ(labels[index], best) << "features " << n_features << ", sample " << index;
            EXPECT_NEAR(distances[index], std::sqrt(best_distance), 1e-9)
                << "features " << n_features << ", sample " << index;
        }
    }
}

// A slow Lloyd: 200 samples on a line, two centroids starting at the first two samples. Each iteration
// moves the boundary by a quarter of the remaining distance, so it takes dozens of iterations to
// converge and every option that stops the loop early is visible in the result. The samples are jittered
// by an irrational fraction so that no sample is ever exactly halfway between the two centroids: the
// tie rule is tested on its own below.
auto slow_line() -> std::vector<double> {
    auto data = std::vector<double>(200);
    for (std::size_t index = 0; index < data.size(); ++index) {
        data[index] =
            static_cast<double>(index) + 0.5 * std::fmod(static_cast<double>(index) * 0.6180339887498949, 1.0);
    }
    return data;
}

auto lloyd_after(std::size_t n_iterations) -> std::vector<double> {
    const auto data      = slow_line();
    auto       centroids = std::vector<double>{data[0], data[1]};
    for (std::size_t iteration = 0; iteration < n_iterations; ++iteration) {
        centroids = oracle_lloyd_step(data, 1, centroids);
    }
    return centroids;
}

TEST(KMeansTest, MaxIterBoundsTheNumberOfIterations) {
    const auto data  = slow_line();
    const auto start = std::vector<double>{data[0], data[1]};

    // the fixture really is slow: three iterations are far from the fixed point
    ASSERT_GT(std::abs(lloyd_after(3)[0] - lloyd_after(200)[0]), 1.0);

    for (const std::size_t max_iter : {1u, 2u, 3u, 7u, 200u}) {
        const auto options = make_options<double>(max_iter, 0.0);

        expect_near_all(fit_from<ffcl::Lloyd>(data, 1, start, *options),
                        lloyd_after(max_iter),
                        "Lloyd, max_iter " + std::to_string(max_iter));
        expect_near_all(fit_from<ffcl::Hamerly>(data, 1, start, *options),
                        lloyd_after(max_iter),
                        "Hamerly, max_iter " + std::to_string(max_iter));
    }
}

// The loop stops when two consecutive states are within `tolerance`, after `patience` more unchanged
// iterations. With a tolerance larger than any move, the second iteration already counts as unchanged.
TEST(KMeansTest, ToleranceEarlyStoppingAndPatienceStopTheLoop) {
    const auto data  = slow_line();
    const auto start = std::vector<double>{data[0], data[1]};
    const auto huge  = 1e9;

    for (const std::size_t patience : {0u, 1u, 3u}) {
        const auto options = make_options<double>(50, huge, patience);

        expect_near_all(fit_from<ffcl::Lloyd>(data, 1, start, *options),
                        lloyd_after(2 + patience),
                        "patience " + std::to_string(patience));
    }
    // without early stopping the tolerance is ignored and every iteration runs
    const auto no_early_stopping = make_options<double>(9, huge, 0, false);
    expect_near_all(fit_from<ffcl::Lloyd>(data, 1, start, *no_early_stopping), lloyd_after(9), "early_stopping(false)");

    // and a zero tolerance runs to convergence
    const auto exact = make_options<double>(500, 0.0);
    expect_near_all(fit_from<ffcl::Hamerly>(data, 1, start, *exact), lloyd_after(500), "tolerance 0");
}

// n_init restarts call the initialiser n_init times and keep the restart with the lowest loss, in
// whichever order the good start comes.
TEST(KMeansTest, NInitRunsEveryRestartAndKeepsTheBestOne) {
    auto&      data       = Fixture::two_blobs();
    const auto n_features = std::size_t{2};

    // both centroids in the first square: a local optimum. One centroid per square: the global one.
    const auto bad  = std::vector<float>{0.0f, 0.0f, 1.0f, 0.0f};
    const auto good = std::vector<float>{0.0f, 0.0f, 9.0f, 9.0f};

    for (const bool good_first : {false, true}) {
        std::size_t n_calls = 0;

        const auto initializer = [&](auto, auto, std::size_t, std::size_t) {
            const auto first_call = n_calls++ == 0;
            return first_call == good_first ? good : bad;
        };
        auto kmeans = ffcl::KMeans<float>(2);
        kmeans.set_options(ffcl::KMeans<float>::Options().n_init(3));
        // Lloyd: from the bad start the second square cannot pull a centroid out of the first one
        const auto centroids = kmeans.fit<ffcl::Lloyd>(data.begin(), data.end(), n_features, initializer);

        EXPECT_EQ(n_calls, 3u);
        ASSERT_EQ(centroids.size(), 4u);
        const auto labels = kmeans.predict(data.begin(), data.end(), n_features);
        EXPECT_NE(labels[0], labels[4]) << "the restart with the lower loss was not kept (good first: " << good_first
                                        << ")";
    }
}

// The restarts are ranked by inertia, the sum of squared distances, not by the sum of unsquared ones.
// One centroid over {0, 0, 0, 10}: from 0 the distances are 0, 0, 0, 10 (sum 10, inertia 100), from 1 they
// are 1, 1, 1, 9 (sum 12, inertia 84). The two conventions therefore keep different starts, and the
// inertia one keeps 1.
TEST(KMeansTest, RestartsAreRankedByInertiaNotByTheUnsquaredSum) {
    const auto data = std::vector<double>{0.0, 0.0, 0.0, 10.0};

    for (const bool use_hamerly : {false, true}) {
        std::size_t n_calls     = 0;
        const auto  initializer = [&](auto, auto, std::size_t, std::size_t) {
            return std::vector<double>{n_calls++ == 0 ? 0.0 : 1.0};
        };

        auto kmeans = ffcl::KMeans<double>(1);
        kmeans.set_options(ffcl::KMeans<double>::Options().n_init(2).max_iter(0));

        const auto centroids = use_hamerly ? kmeans.fit<ffcl::Hamerly>(data.begin(), data.end(), 1, initializer)
                                           : kmeans.fit<ffcl::Lloyd>(data.begin(), data.end(), 1, initializer);

        ASSERT_EQ(centroids.size(), 1u) << (use_hamerly ? "Hamerly" : "Lloyd");
        EXPECT_EQ(centroids[0], 1.0) << (use_hamerly ? "Hamerly" : "Lloyd");
    }
}

// `total_deviation` stays the sum of the distances and `inertia` is the same sum with every distance
// squared. The ranking metric follows the feature type, so integral features are squared Manhattan
// distances.
TEST(KMeansTest, InertiaIsTheSumOfSquaredDistances) {
    using FloatIt = std::vector<double>::const_iterator;
    using IntIt   = std::vector<std::int32_t>::const_iterator;

    const auto float_samples = std::vector<double>{0.0, 0.0, 3.0, 4.0};
    const auto int_samples   = std::vector<std::int32_t>{0, 0, 3, 4};
    const auto centroid      = std::vector<double>{0.0, 0.0};
    const auto int_centroid  = std::vector<std::int32_t>{0, 0};

    const auto lloyd =
        ffcl::Lloyd<FloatIt>(std::make_tuple(float_samples.cbegin(), float_samples.cend(), std::size_t{2}), centroid);
    const auto hamerly =
        ffcl::Hamerly<FloatIt>(std::make_tuple(float_samples.cbegin(), float_samples.cend(), std::size_t{2}), centroid);

    EXPECT_DOUBLE_EQ(lloyd.total_deviation(), 5.0);
    EXPECT_DOUBLE_EQ(lloyd.inertia(), 25.0);
    EXPECT_DOUBLE_EQ(hamerly.total_deviation(), 5.0);
    EXPECT_DOUBLE_EQ(hamerly.inertia(), 25.0);

    // Manhattan: 0 + (3 + 4), squared: 0 + 49
    const auto int_lloyd =
        ffcl::Lloyd<IntIt>(std::make_tuple(int_samples.cbegin(), int_samples.cend(), std::size_t{2}), int_centroid);
    const auto int_hamerly =
        ffcl::Hamerly<IntIt>(std::make_tuple(int_samples.cbegin(), int_samples.cend(), std::size_t{2}), int_centroid);

    EXPECT_EQ(int_lloyd.total_deviation(), 7);
    EXPECT_EQ(int_lloyd.inertia(), 49);
    EXPECT_EQ(int_hamerly.total_deviation(), 7);
    EXPECT_EQ(int_hamerly.inertia(), 49);
}

// Restarts run in parallel when threads are enabled; the kept result must not depend on the thread
// count. A deterministic initialiser removes the random start from the comparison.
TEST(KMeansTest, RestartsDoNotDependOnTheThreadCount) {
    using T = double;

    auto data = Oracle::lattice_samples<T>(3000, 3, 4321, 1024);

    const auto fit_with_threads = [&](int n_threads) {
        std::size_t n_calls     = 0;
        const auto  initializer = [&](auto, auto, std::size_t n_features, std::size_t k) {
            return initial_centroids(data, n_features, k, 7 + n_calls++);
        };
#if defined(_OPENMP) && defined(THREADS_ENABLED) && THREADS_ENABLED
        const auto previous_threads = omp_get_max_threads();
        omp_set_num_threads(n_threads);
#else
        (void)n_threads;
#endif
        auto kmeans = ffcl::KMeans<T>(6);
        kmeans.set_options(ffcl::KMeans<T>::Options().n_init(4).tolerance(0.0));
        const auto centroids = kmeans.fit(data.begin(), data.end(), 3, initializer);
#if defined(_OPENMP) && defined(THREADS_ENABLED) && THREADS_ENABLED
        omp_set_num_threads(previous_threads);
#endif
        return centroids;
    };
    EXPECT_EQ(fit_with_threads(1), fit_with_threads(4));
}

// The README: Hamerly has "the same assignment rule (ties go to the lowest centroid index) and so the
// same clustering" as Lloyd. On integer-valued samples a sample can be exactly halfway between two
// centroids. Lloyd then assigns it to the centroid with the lower index; Hamerly has to make the same
// choice, otherwise the two converge to different centroids from the same start.
TEST(KMeansTest, LloydAndHamerlyBreakTiesTheSameWay) {
    auto data = std::vector<double>(200);
    std::iota(data.begin(), data.end(), 0.0);

    const auto start = std::vector<double>{0.0, 1.0};
    const auto exact = make_options<double>(500, 0.0);

    // after one step the centroids are 0 and 100, so sample 50 sits exactly between them
    const auto lloyd   = fit_from<ffcl::Lloyd>(data, 1, start, *exact);
    const auto hamerly = fit_from<ffcl::Hamerly>(data, 1, start, *exact);

    EXPECT_EQ(lloyd, hamerly) << "Lloyd converged to {" << lloyd[0] << ", " << lloyd[1] << "}, Hamerly to {"
                              << hamerly[0] << ", " << hamerly[1] << "}";
}

// Hamerly moves each sample's lower bound down by how far the other centroids moved. For unsigned
// samples the subtraction wrapped below 0 to a huge bound, and the sample kept a centroid that was no
// longer its nearest: on {5, 2, 6, 12} from {5, 6}, Lloyd<unsigned> converges to {4, 12} and
// Hamerly<unsigned> stopped at {3, 9}. The start is given through the initializer, so that both fits
// begin from the same centroids.
template <typename T>
void expect_hamerly_matches_lloyd_on_integral_samples(const std::vector<T>& data, const std::vector<T>& start) {
    const auto fit = [&](auto algorithm_tag) {
        auto kmeans = ffcl::KMeans<T>(start.size(), start);
        kmeans.set_options(typename ffcl::KMeans<T>::Options().max_iter(100).tolerance(T{0}));
        const auto initializer = [&start](auto, auto, std::size_t, std::size_t) { return start; };
        if constexpr (decltype(algorithm_tag)::value) {
            return kmeans.template fit<ffcl::Hamerly>(data.begin(), data.end(), 1, initializer);
        } else {
            return kmeans.template fit<ffcl::Lloyd>(data.begin(), data.end(), 1, initializer);
        }
    };
    EXPECT_EQ(fit(std::true_type{}), fit(std::false_type{}));
}

TEST(KMeansTest, HamerlyMatchesLloydOnUnsignedSamples) {
    expect_hamerly_matches_lloyd_on_integral_samples<unsigned>({5, 2, 6, 12}, {5, 6});
    expect_hamerly_matches_lloyd_on_integral_samples<int>({5, 2, 6, 12}, {5, 6});
}

// k-means++ draws against floating point weights, and for integral samples it stopped at a static_assert:
// KMeans<int> and KMeans<unsigned> did not compile with the default initializer. Two groups far apart
// must end with one centroid each, at the (truncated) mean of the group.
template <typename T>
void expect_default_fit_of_integral_samples() {
    const auto data = std::vector<T>{0, 1, 2, 1000, 1001, 1002};

    for (const bool use_hamerly : {false, true}) {
        auto kmeans = ffcl::KMeans<T>(2);
        kmeans.set_options(typename ffcl::KMeans<T>::Options().n_init(4));

        auto centroids = use_hamerly ? kmeans.template fit<ffcl::Hamerly>(data.begin(), data.end(), 1)
                                     : kmeans.template fit<ffcl::Lloyd>(data.begin(), data.end(), 1);
        std::sort(centroids.begin(), centroids.end());
        EXPECT_EQ(centroids, (std::vector<T>{1, 1001})) << (use_hamerly ? "Hamerly" : "Lloyd");
    }
    const auto chained = ffcl::kmeansplusplus::make_centroids_from_previous_centroid(data.begin(), data.end(), 1, 2);
    EXPECT_EQ(chained.size(), 2u);
}

TEST(KMeansTest, KMeansPlusPlusStartsIntegralSamples) {
    expect_default_fit_of_integral_samples<int>();
    expect_default_fit_of_integral_samples<unsigned>();
}

// Every fit starts from the constructor's centroids, or from the initializer when there are none, never
// from the previous fit's result. Refitting 16 values as four 4-feature samples after a fit on eight
// 2-feature samples threw ("initial centroids ... 4 given, 8 expected"), and a refit with max_iter(0)
// returned the previous fit's centroids instead of the constructor's.
TEST(KMeansTest, ARefitDoesNotStartFromThePreviousFit) {
    auto& data = Fixture::two_blobs();

    auto kmeans = ffcl::KMeans<float>(2);
    EXPECT_EQ(kmeans.fit<ffcl::Lloyd>(data.begin(), data.end(), 2).size(), 4u);
    const auto refitted = kmeans.fit<ffcl::Lloyd>(data.begin(), data.end(), 4);
    EXPECT_EQ(refitted.size(), 8u);
    EXPECT_EQ(kmeans.predict(data.begin(), data.end(), 4).size(), 4u);

    const auto start  = std::vector<float>{0.0f, 0.0f, 1.0f, 0.0f};
    auto       seeded = ffcl::KMeans<float>(2, start);
    const auto fitted = seeded.fit<ffcl::Lloyd>(data.begin(), data.end(), 2);
    EXPECT_NE(fitted, start);

    seeded.set_options(ffcl::KMeans<float>::Options().max_iter(0));
    EXPECT_EQ(seeded.fit<ffcl::Lloyd>(data.begin(), data.end(), 2), start);
}

// ------------------------------------------------------------------------------------------------
//  Degenerate options
// ------------------------------------------------------------------------------------------------

// max_iter(0) runs no iteration: the result is the start, not an empty set of centroids that makes
// predict() silently return nothing.
TEST(KMeansTest, MaxIterZeroKeepsTheStartingCentroids) {
    auto&      data  = Fixture::two_blobs();
    const auto start = std::vector<float>{0.0f, 0.0f, 9.0f, 9.0f};

    for (const bool use_hamerly : {false, true}) {
        auto kmeans = ffcl::KMeans<float>(2, start);
        kmeans.set_options(ffcl::KMeans<float>::Options().max_iter(0));

        const auto centroids = use_hamerly ? kmeans.fit<ffcl::Hamerly>(data.begin(), data.end(), 2)
                                           : kmeans.fit<ffcl::Lloyd>(data.begin(), data.end(), 2);
        EXPECT_EQ(centroids, start) << (use_hamerly ? "Hamerly" : "Lloyd");
        EXPECT_EQ(kmeans.predict(data.begin(), data.end(), 2).size(), 8u) << (use_hamerly ? "Hamerly" : "Lloyd");
    }
}

// Zero centroids cannot be placed: the fit rejects them instead of silently returning one centroid.
TEST(KMeansTest, ZeroCentroidsAreRejected) {
    auto& data = Fixture::two_blobs();

    auto kmeans = ffcl::KMeans<float>(0);
    EXPECT_THROW(kmeans.fit(data.begin(), data.end(), 2), std::invalid_argument);
}

// n_init(0) asks for no restart at all. It used to read past an empty state vector; it is rejected.
TEST(KMeansTest, NInitZeroIsRejected) {
    auto& data   = Fixture::two_blobs();
    auto  kmeans = ffcl::KMeans<float>(2);
    kmeans.set_options(ffcl::KMeans<float>::Options().n_init(0));

    EXPECT_THROW(kmeans.fit(data.begin(), data.end(), 2), std::invalid_argument);
}

// User-provided starting centroids have to be n_centroids rows of n_features finite values.
TEST(KMeansTest, InvalidStartingCentroidsAreRejected) {
    auto&      data = Fixture::two_blobs();
    const auto nan  = std::numeric_limits<float>::quiet_NaN();
    const auto inf  = std::numeric_limits<float>::infinity();

    for (const auto& start :
         {std::vector<float>{0.0f, 0.0f, 9.0f}, std::vector<float>{0.0f, 0.0f, 9.0f, 9.0f, 1.0f, 1.0f}}) {
        for (const bool use_hamerly : {false, true}) {
            auto kmeans = ffcl::KMeans<float>(2, start);
            EXPECT_THROW(use_hamerly ? kmeans.fit<ffcl::Hamerly>(data.begin(), data.end(), 2)
                                     : kmeans.fit<ffcl::Lloyd>(data.begin(), data.end(), 2),
                         std::invalid_argument)
                << start.size() << " starting values, " << (use_hamerly ? "Hamerly" : "Lloyd");
        }
    }
#if FFCL_VALIDATE_INPUT == 1
    for (const auto& start : {std::vector<float>{0.0f, nan, 9.0f, 9.0f}, std::vector<float>{0.0f, 0.0f, inf, 9.0f}}) {
        for (const bool use_hamerly : {false, true}) {
            auto kmeans = ffcl::KMeans<float>(2, start);
            EXPECT_THROW(use_hamerly ? kmeans.fit<ffcl::Hamerly>(data.begin(), data.end(), 2)
                                     : kmeans.fit<ffcl::Lloyd>(data.begin(), data.end(), 2),
                         std::invalid_argument);
        }
    }
#else
    static_cast<void>(nan);
    static_cast<void>(inf);
#endif
}

// The initializer's centroids are a start like the constructor's and are held to the same contract. A
// start of one or three centroids for n_centroids = 2 was fitted as it was, returning another number of
// centroids than asked for, and a NaN coordinate went into the fit.
TEST(KMeansTest, InvalidInitializerCentroidsAreRejected) {
    auto&      data = Fixture::two_blobs();
    const auto nan  = std::numeric_limits<float>::quiet_NaN();

    auto starts = std::vector<std::vector<float>>{{1.0f, 1.0f}, {0.0f, 0.0f, 9.0f, 9.0f, 1.0f, 1.0f}};
#if FFCL_VALIDATE_INPUT == 1
    starts.push_back({nan, 0.0f, 5.0f, 5.0f});
#else
    static_cast<void>(nan);
#endif
    for (const auto& start : starts) {
        for (const bool use_hamerly : {false, true}) {
            const auto initializer = [&start](auto, auto, std::size_t, std::size_t) { return start; };

            auto kmeans = ffcl::KMeans<float>(2);
            EXPECT_THROW(use_hamerly ? kmeans.fit<ffcl::Hamerly>(data.begin(), data.end(), 2, initializer)
                                     : kmeans.fit<ffcl::Lloyd>(data.begin(), data.end(), 2, initializer),
                         std::invalid_argument)
                << start.size() << " starting values, " << (use_hamerly ? "Hamerly" : "Lloyd");
        }
    }
    const auto valid  = [](auto, auto, std::size_t, std::size_t) { return std::vector<float>{0.0f, 0.0f, 9.0f, 9.0f}; };
    auto       kmeans = ffcl::KMeans<float>(2);
    EXPECT_EQ(kmeans.fit<ffcl::Lloyd>(data.begin(), data.end(), 2, valid).size(), 4u);
}

// More centroids than samples: every sample still gets a valid label and its distance to the nearest
// centroid is zero, because every sample can have a centroid of its own.
TEST(KMeansTest, MoreCentroidsThanSamplesStillLabelsEverySample) {
    auto& data = Fixture::two_blobs();

    for (const bool use_hamerly : {false, true}) {
        auto       kmeans    = ffcl::KMeans<float>(10);
        const auto centroids = use_hamerly ? kmeans.fit<ffcl::Hamerly>(data.begin(), data.end(), 2)
                                           : kmeans.fit<ffcl::Lloyd>(data.begin(), data.end(), 2);
        EXPECT_EQ(centroids.size(), 20u);

        const auto labels = kmeans.predict(data.begin(), data.end(), 2);
        ASSERT_EQ(labels.size(), 8u);
        for (const auto label : labels) {
            EXPECT_LT(label, 10u);
        }
        for (const auto distance : kmeans.forward(data.begin(), data.end(), 2)) {
            EXPECT_EQ(distance, 0.0f);
        }
    }
}

// The centroids are rows of the feature count the fit saw. A range read with another feature count used to
// be labelled against a reshaped centroid array without an error (fit with 2 features, predict with 4:
// every label 0).
TEST(KMeansTest, PredictAndForwardRejectAnotherFeatureCountThanTheFit) {
    auto& data = Fixture::two_blobs();

    auto kmeans = ffcl::KMeans<float>(2, std::vector<float>{0.0f, 0.0f, 9.0f, 9.0f});
    kmeans.fit<ffcl::Lloyd>(data.begin(), data.end(), 2);

    for (const std::size_t n_features : {1u, 4u, 8u}) {
        EXPECT_THROW(kmeans.predict(data.begin(), data.end(), n_features), std::invalid_argument) << n_features;
        EXPECT_THROW(kmeans.forward(data.begin(), data.end(), n_features), std::invalid_argument) << n_features;
    }
    EXPECT_EQ(kmeans.predict(data.begin(), data.end(), 2).size(), 8u);

    // centroids given to the constructor, no fit: the same rule
    const auto unfitted = ffcl::KMeans<float>(2, std::vector<float>{0.0f, 0.0f, 9.0f, 9.0f});
    EXPECT_THROW(unfitted.predict(data.begin(), data.end(), 1), std::invalid_argument);
    EXPECT_EQ(unfitted.predict(data.begin(), data.end(), 2).size(), 8u);
}

// Before any fit there is nothing to predict with.
TEST(KMeansTest, PredictBeforeFitReturnsNothing) {
    auto& data   = Fixture::two_blobs();
    auto  kmeans = ffcl::KMeans<float>(2);

    EXPECT_TRUE(kmeans.predict(data.begin(), data.end(), 2).empty());
    EXPECT_TRUE(kmeans.forward(data.begin(), data.end(), 2).empty());
}

// The loss a restart is ranked on is the loss of the centroids it returns: the sum of the distances from every
// sample to its nearest centroid. Hamerly summed the distances to the centroids the samples were assigned to before
// the last update, so a restart stopped by max_iter was ranked on a stale quantity, unlike Lloyd's.
TEST(KMeansTest, TotalDeviationIsTheLossOfTheCurrentCentroids) {
    constexpr std::size_t kFeatures = 2;
    constexpr std::size_t kSamples  = 90;

    // three overlapping blobs, so that a step moves samples between clusters
    auto engine = std::mt19937{11};
    auto spread = std::uniform_real_distribution<double>(-2.5, 2.5);
    auto data   = std::vector<double>{};
    for (std::size_t index = 0; index < kSamples; ++index) {
        const double centres[3][2] = {{0.0, 0.0}, {1.0, 0.5}, {2.0, 2.0}};
        data.push_back(centres[index % 3][0] + spread(engine));
        data.push_back(centres[index % 3][1] + spread(engine));
    }
    const auto loss_of = [&](const std::vector<double>& centroids) {
        auto loss = 0.0;
        for (std::size_t index = 0; index < kSamples; ++index) {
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
    const auto descriptor = std::make_tuple(data.begin(), data.end(), kFeatures);

    for (const std::size_t first : {0u, 7u, 31u}) {
        auto start = std::vector<double>{};
        for (const std::size_t sample : {first, first + 1, first + 2}) {
            start.insert(start.end(),
                         data.begin() + static_cast<std::ptrdiff_t>(sample * kFeatures),
                         data.begin() + static_cast<std::ptrdiff_t>((sample + 1) * kFeatures));
        }
        auto lloyd   = ffcl::Lloyd<std::vector<double>::iterator>(descriptor, start);
        auto hamerly = ffcl::Hamerly<std::vector<double>::iterator>(descriptor, start);

        for (std::size_t n_steps = 0; n_steps <= 3; ++n_steps) {
            const auto label             = "start " + std::to_string(first) + ", " + std::to_string(n_steps) + " steps";
            auto       lloyd_centroids   = start;
            auto       hamerly_centroids = start;
            if (n_steps > 0) {
                lloyd_centroids   = lloyd.step();
                hamerly_centroids = hamerly.step();
            }
            EXPECT_NEAR(lloyd.total_deviation(), loss_of(lloyd_centroids), 1e-9) << "Lloyd, " << label;
            EXPECT_NEAR(hamerly.total_deviation(), loss_of(hamerly_centroids), 1e-9) << "Hamerly, " << label;
        }
    }
}

// KMeans(0) is refused by its own guard, whatever the initializer returns: one that returns exactly
// n_centroids * n_features values (none) passes every size check, so only the guard can refuse it.
TEST(KMeansTest, ZeroCentroidsAreRejectedWhateverTheInitializer) {
    auto&      data        = Fixture::two_blobs();
    const auto initializer = [](auto, auto, std::size_t, std::size_t n_centroids) {
        return std::vector<float>(n_centroids * 2);
    };
    for (const bool use_hamerly : {false, true}) {
        auto kmeans = ffcl::KMeans<float>(0);
        EXPECT_THROW(use_hamerly ? kmeans.fit<ffcl::Hamerly>(data.begin(), data.end(), 2, initializer)
                                 : kmeans.fit<ffcl::Lloyd>(data.begin(), data.end(), 2, initializer),
                     std::invalid_argument)
            << (use_hamerly ? "Hamerly" : "Lloyd");
    }
}

// A fit needs at least one feature: zero features divided by zero in the sample count.
TEST(KMeansTest, ZeroFeaturesAreRejected) {
    auto buffer = std::vector<float>(5);
    auto kmeans = ffcl::KMeans<float>(2);
    EXPECT_THROW(kmeans.fit(buffer.begin(), buffer.end(), 0), std::invalid_argument);
    EXPECT_THROW(kmeans.fit(buffer.begin(), buffer.begin(), 0), std::invalid_argument);
}

// `Options::seed` seeds the engine every start of a fit is drawn from. With `max_iter(0)` a fit returns its best start,
// so the starts themselves are compared: the same seed draws the same ones, in a new instance or after
// `set_options`, and another seed draws others. The full fit is then the same too.
TEST(KMeansTest, ASeedReproducesTheStarts) {
    auto data = Fixture::uniform_samples(300, 2, 0.0F, 10.0F);

    using OptionsType = ffcl::KMeans<float>::Options;

    const auto fit_with = [&](const OptionsType& options) {
        auto kmeans = ffcl::KMeans<float>(5, options);
        return kmeans.fit(data.begin(), data.end(), 2);
    };
    const auto first = fit_with(OptionsType().n_init(3).max_iter(0).seed(7));
    ASSERT_EQ(first.size(), 10u);

    EXPECT_EQ(fit_with(OptionsType().n_init(3).max_iter(0).seed(7)), first);
    EXPECT_NE(fit_with(OptionsType().n_init(3).max_iter(0).seed(8)), first);

    // `set_options` copies the seed with the other fields
    auto kmeans = ffcl::KMeans<float>(5);
    kmeans.set_options(OptionsType().n_init(3).max_iter(0).seed(7));
    EXPECT_EQ(kmeans.fit(data.begin(), data.end(), 2), first);

    EXPECT_EQ(fit_with(OptionsType().n_init(3).seed(7)), fit_with(OptionsType().n_init(3).seed(7)));
}

// An initializer that takes an engine as its fifth argument draws from the fit's engine, so the seed reaches it: a
// lambda, and a library initializer passed as a function pointer, whose engine parameter has a default.
TEST(KMeansTest, ASeedReachesAnInitializerThatTakesTheEngine) {
    auto data = Fixture::uniform_samples(300, 2, 0.0F, 10.0F);

    using SamplesIterator = std::vector<float>::iterator;

    const auto uniform_start = [](SamplesIterator                         first,
                                  SamplesIterator                         last,
                                  std::size_t                             n_features,
                                  std::size_t                             n_centroids,
                                  ffcl::common::math::random::EngineType& engine) {
        return ffcl::common::math::random::init_uniform(first, last, n_features, n_centroids, engine);
    };
    const auto fit_with = [&](std::uint64_t seed, const auto& initializer) {
        auto kmeans = ffcl::KMeans<float>(4, ffcl::KMeans<float>::Options().n_init(2).max_iter(0).seed(seed));
        return kmeans.fit(data.begin(), data.end(), 2, initializer);
    };
    const auto first = fit_with(11, uniform_start);

    EXPECT_EQ(fit_with(11, uniform_start), first);
    EXPECT_NE(fit_with(12, uniform_start), first);

    const auto spatial_first = fit_with(11, ffcl::common::math::random::init_spatial_uniform<SamplesIterator>);
    EXPECT_EQ(fit_with(11, ffcl::common::math::random::init_spatial_uniform<SamplesIterator>), spatial_first);
}

}  // namespace
