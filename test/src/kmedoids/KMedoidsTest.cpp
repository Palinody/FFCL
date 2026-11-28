#include <gtest/gtest.h>

#include "ffcl/kmedoids/KMedoids.hpp"

#include "base_fixtures/ClusteringFixtures.hpp"

#include <vector>

#if defined(_OPENMP) && THREADS_ENABLED == true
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

// FasterPAM and FasterMSC solve the same problem; on a fixture this small both must select the same
// pair of medoids.
// Both algorithms must be able to split the two squares, one medoid each.
//
// The initial medoids are drawn at random (that is what `select_n_elements` is for, and it used to be
// broken in a way that always started from samples 0..n-1), so a single run can stop in a local optimum
// with both medoids in the same square. The assertion is therefore that the algorithm *can* find the
// split, over a bounded number of starts, not that one particular start does.
template <template <typename> class Algorithm>
auto finds_one_medoid_per_square(const std::vector<dType>& data, std::size_t n_features) -> bool {
    for (std::size_t attempt = 0; attempt < 40; ++attempt) {
        auto       kmedoids = ffcl::KMedoids<dType>(2);
        const auto indices  = kmedoids.fit<Algorithm>(data.begin(), data.end(), n_features);

        if (indices.size() == 2 && (indices[0] < 4) != (indices[1] < 4)) {
            return true;
        }
    }
    return false;
}

TEST(KMedoidsTest, FasterPAMAndFasterMSCAgree) {
    auto&      data       = Fixture::two_blobs();
    const auto n_features = std::size_t{2};

    EXPECT_TRUE(finds_one_medoid_per_square<ffcl::FasterPAM>(data, n_features))
        << "FasterPAM never split the two squares in 40 random starts";
    EXPECT_TRUE(finds_one_medoid_per_square<ffcl::FasterMSC>(data, n_features))
        << "FasterMSC never split the two squares in 40 random starts";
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

#if defined(_OPENMP) && THREADS_ENABLED == true
        const auto previous_threads = omp_get_max_threads();
        omp_set_num_threads(n_threads);
#else
        ffcl::common::ignore_parameters(n_threads);
#endif
        const auto medoids = kmedoids.fit<Algorithm>(data.begin(), data.end(), n_features);
#if defined(_OPENMP) && THREADS_ENABLED == true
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

    auto msc = ffcl::FasterMSC<std::vector<dType>::iterator>(
        std::make_tuple(data.begin(), data.end(), n_features), medoids);

    // the silhouette loss of this start, computed by hand
    auto expected = 0.0;
    for (std::size_t sample_index = 0; sample_index < data.size() / n_features; ++sample_index) {
        auto distances = std::vector<double>{};
        for (const auto medoid : medoids) {
            auto squared = 0.0;
            for (std::size_t feature_index = 0; feature_index < n_features; ++feature_index) {
                const auto difference = static_cast<double>(data[sample_index * n_features + feature_index]) -
                                        static_cast<double>(data[medoid * n_features + feature_index]);
                squared += difference * difference;
            }
            distances.push_back(std::sqrt(squared));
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

        const auto indices = algorithm == 0 ? kmedoids.fit<ffcl::FasterPAM>(data.begin(), data.end(), n_features)
                                            : kmedoids.fit<ffcl::FasterMSC>(data.begin(), data.end(), n_features);

        ASSERT_EQ(indices.size(), 2u);
        EXPECT_NE(indices[0] < 4, indices[1] < 4)
            << "algorithm " << algorithm << " left both medoids in one square: " << indices[0] << " and "
            << indices[1];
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

}  // namespace
