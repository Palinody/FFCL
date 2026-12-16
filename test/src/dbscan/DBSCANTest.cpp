#include <gtest/gtest.h>

#include "ffcl/dbscan/DBSCAN.hpp"

#include "base_fixtures/ClusteringFixtures.hpp"
#include "base_fixtures/Oracles.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numeric>
#include <span>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#if defined(_OPENMP) && defined(THREADS_ENABLED) && THREADS_ENABLED == true
#include <omp.h>
#endif

namespace {

using dType = float;

namespace Fixture = ffcl::fixtures;

// With radius 2 only the four points of a square are mutual neighbours: the distance between the
// corners of one square is sqrt(2) < 2 and the distance between the two squares is 8 > 2.
TEST(DBSCANTest, SeparatesTwoWellSeparatedSquares) {
    auto&      data       = Fixture::two_blobs();
    const auto n_features = std::size_t{2};

    const auto predictions = Fixture::run_dbscan(data, n_features, 2.0f, 3);

    ASSERT_EQ(predictions.size(), 8u);

    // exactly two clusters, no noise
    EXPECT_EQ(Fixture::count_clusters(predictions, std::size_t{0}), 2u);
    EXPECT_EQ(std::count(predictions.begin(), predictions.end(), std::size_t{0}), 0);

    // all four points of a square share a label, and the two squares do not
    EXPECT_EQ(predictions[0], predictions[1]);
    EXPECT_EQ(predictions[0], predictions[2]);
    EXPECT_EQ(predictions[0], predictions[3]);

    EXPECT_EQ(predictions[4], predictions[5]);
    EXPECT_EQ(predictions[4], predictions[6]);
    EXPECT_EQ(predictions[4], predictions[7]);

    EXPECT_NE(predictions[0], predictions[4]);
}

// The isolated points are further than `radius` from everything else, so they cannot become core
// points and must be labelled noise (label 0).
TEST(DBSCANTest, IsolatedPointsAreNoise) {
    auto&      data       = Fixture::two_blobs_with_outliers();
    const auto n_features = std::size_t{2};

    constexpr std::size_t kLeftOutlier  = 8;
    constexpr std::size_t kRightOutlier = 9;

    const auto predictions = Fixture::run_dbscan(data, n_features, 2.0f, 3);

    ASSERT_EQ(predictions.size(), 10u);

    EXPECT_EQ(predictions[kLeftOutlier], 0u);
    EXPECT_EQ(predictions[kRightOutlier], 0u);

    // the two squares are still recovered
    EXPECT_EQ(predictions[0], predictions[1]);
    EXPECT_NE(predictions[0], predictions[4]);
    EXPECT_NE(predictions[0], 0u);
    EXPECT_NE(predictions[4], 0u);
}

// A radius large enough to bridge the two squares makes the whole fixture a single cluster.
TEST(DBSCANTest, LargeRadiusMergesEverything) {
    auto&      data       = Fixture::two_blobs();
    const auto n_features = std::size_t{2};

    const auto predictions = Fixture::run_dbscan(data, n_features, 20.0f, 2);

    EXPECT_EQ(Fixture::count_clusters(predictions, std::size_t{0}), 1u);
}

// Every sample is its own label source: a radius with no neighbours at all must leave everything
// labelled noise.
TEST(DBSCANTest, TinyRadiusLabelsEverythingAsNoise) {
    auto&      data       = Fixture::two_blobs();
    const auto n_features = std::size_t{2};

    const auto predictions = Fixture::run_dbscan(data, n_features, 0.01f, 2);

    EXPECT_EQ(Fixture::count_clusters(predictions, std::size_t{0}), 0u);
    EXPECT_EQ(std::count(predictions.begin(), predictions.end(), std::size_t{0}), predictions.size());
}

// A reference DBSCAN over every pair, used to check the tree-accelerated one.
//
// The accelerated query prunes whole subtrees: a sibling is skipped as soon as its bounding box
// misses the radius. An error there does not crash, it silently loses neighbours, which changes the
// clusters. So the labels are compared against an implementation that cannot prune anything.
auto reference_dbscan(const std::vector<dType>& data, std::size_t n_features, dType radius, std::size_t min_samples)
    -> std::vector<std::size_t> {
    const std::size_t n_samples = data.size() / n_features;

    auto neighbours_of = [&](std::size_t sample_index) {
        auto neighbours = std::vector<std::size_t>{};
        for (std::size_t other_index = 0; other_index < n_samples; ++other_index) {
            const auto squared_distance =
                Fixture::reference_squared_euclidean_distance(data.data() + sample_index * n_features,
                                                              data.data() + other_index * n_features,
                                                              n_features);

            if (squared_distance < radius * radius) {
                neighbours.push_back(other_index);
            }
        }
        return neighbours;
    };

    auto        visited       = std::vector<bool>(n_samples, false);
    auto        predictions   = std::vector<std::size_t>(n_samples, 0);
    std::size_t cluster_label = 0;

    for (std::size_t candidate = 0; candidate < n_samples; ++candidate) {
        if (visited[candidate]) {
            continue;
        }
        visited[candidate] = true;

        auto neighbours = neighbours_of(candidate);

        // same comparison as the implementation under test
        if (neighbours.size() > min_samples) {
            predictions[candidate] = ++cluster_label;

            for (std::size_t k = 0; k < neighbours.size(); ++k) {
                const auto neighbour = neighbours[k];
                if (!visited[neighbour]) {
                    visited[neighbour] = true;
                    auto inner         = neighbours_of(neighbour);
                    if (inner.size() > min_samples) {
                        neighbours.insert(neighbours.end(), inner.begin(), inner.end());
                    }
                    predictions[neighbour] = cluster_label;
                } else if (predictions[neighbour] == 0) {
                    predictions[neighbour] = cluster_label;
                }
            }
        }
    }
    return predictions;
}

// Deterministic points spread over a grid with jitter, so the fixture exercises many clusters, noise
// and pruning decisions instead of a single clean split.
auto gapped_grid(std::size_t n_side) -> std::vector<dType> {
    auto data = std::vector<dType>{};

    std::size_t state = 12345;

    auto next_random = [&state]() {
        state = state * 1103515245 + 12345;
        return static_cast<dType>((state / 65536) % 1000) / 1000.0F;
    };

    for (std::size_t i = 0; i < n_side; ++i) {
        for (std::size_t j = 0; j < n_side; ++j) {
            data.push_back(static_cast<dType>(i) + next_random());
            data.push_back(static_cast<dType>(j) + next_random());
        }
    }
    return data;
}

// The accelerated labels must match the ones a pruning-free implementation produces, including which
// samples end up as noise.
TEST(DBSCANTest, MatchesReferenceOnAGridWithWidelySpreadPoints) {
    auto       data       = gapped_grid(/*n_side=*/18);  // 324 samples
    const auto n_features = std::size_t{2};
    const auto radius     = 1.05F;

    const auto expected = reference_dbscan(data, n_features, radius, 5);

    const auto predictions = Fixture::run_dbscan(data, n_features, radius, 5);

    ASSERT_EQ(predictions.size(), expected.size());
    for (std::size_t sample_index = 0; sample_index < predictions.size(); ++sample_index) {
        EXPECT_EQ(predictions[sample_index] == 0, expected[sample_index] == 0)
            << "sample " << sample_index << " disagrees on being noise";
    }
    EXPECT_TRUE(Fixture::same_partition(predictions, expected)) << "the partitions differ";
    EXPECT_EQ(predictions, expected) << "the labels differ";
    EXPECT_GT(Fixture::count_clusters(predictions, std::size_t{0}), 1u) << "the fixture must split";
}

// A radius large enough to reach across the whole grid: one cluster, no pruning can be too aggressive
// without changing that.
TEST(DBSCANTest, MatchesReferenceWithARadiusSpanningEveryPoint) {
    auto       data       = gapped_grid(/*n_side=*/12);  // 144 samples
    const auto n_features = std::size_t{2};
    const auto radius     = 50.0F;

    const auto expected = reference_dbscan(data, n_features, radius, 3);

    const auto predictions = Fixture::run_dbscan(data, n_features, radius, 3);

    ASSERT_EQ(predictions.size(), expected.size());
    EXPECT_TRUE(Fixture::same_partition(predictions, expected));
    EXPECT_EQ(Fixture::count_clusters(predictions, std::size_t{0}), 1u);
}

// A border point visited and labelled noise before any cluster reaches it must still end up in the
// cluster whose core point covers it.
//
// The sample at index 0 is the border point: it sits within the radius of the second dense block but
// not of the first, so it is only reached once the expansion has already moved on to the second block.
// Being visited first, it is labelled noise and skipped by the frontier, which is the order that used
// to lose it.
TEST(DBSCANTest, BorderPointsVisitedBeforeTheirClusterAreNotLost) {
    const auto n_features  = std::size_t{2};
    const auto radius      = 0.5F;
    const auto min_samples = std::size_t{5};

    auto data = std::vector<dType>{
        // index 0: the border point, four neighbours, so not core at this minimum
        0.80F,
        0.00F,
        // indices 1-5: first dense block, core
        0.00F,
        0.00F,
        0.05F,
        0.00F,
        0.00F,
        0.05F,
        0.05F,
        0.05F,
        0.10F,
        0.00F,
        // indices 6-8: second dense block, core, and within reach of the border point
        0.40F,
        0.00F,
        0.42F,
        0.02F,
        0.42F,
        -0.02F,
        // index 9: genuine noise
        10.0F,
        10.0F,
    };

    const auto expected = reference_dbscan(data, n_features, radius, min_samples);

    const auto predictions = Fixture::run_dbscan(data, n_features, radius, min_samples);

    ASSERT_EQ(predictions.size(), expected.size());
    EXPECT_NE(predictions[0], 0u) << "the border point belongs to the block's cluster";
    EXPECT_EQ(predictions[0], predictions[1]) << "and carries that cluster's label";
    EXPECT_EQ(predictions[9], 0u) << "the far sample stays noise";
    EXPECT_TRUE(Fixture::same_partition(predictions, expected));
}

// A deterministic jittered grid in `n_features` dimensions, for the dimensions the grid path is used
// in. The points are spread far enough apart that many of them are noise and the pruning decisions
// matter.
auto gapped_grid_nd(std::size_t n_side, std::size_t n_features) -> std::vector<dType> {
    auto        data  = std::vector<dType>{};
    std::size_t state = 424242;

    auto next_random = [&state]() {
        state = state * 1103515245 + 12345;
        return static_cast<dType>((state / 65536) % 1000) / 1000.0F;
    };

    // straightforward nested loops for the dimensions the tests use
    if (n_features == 1) {
        for (std::size_t i = 0; i < n_side; ++i) {
            data.push_back(static_cast<dType>(i) + next_random());
        }
    } else if (n_features == 2) {
        for (std::size_t i = 0; i < n_side; ++i) {
            for (std::size_t j = 0; j < n_side; ++j) {
                data.push_back(static_cast<dType>(i) + next_random());
                data.push_back(static_cast<dType>(j) + next_random());
            }
        }
    } else {
        for (std::size_t i = 0; i < n_side; ++i) {
            for (std::size_t j = 0; j < n_side; ++j) {
                for (std::size_t k = 0; k < n_side; ++k) {
                    data.push_back(static_cast<dType>(i) + next_random());
                    data.push_back(static_cast<dType>(j) + next_random());
                    data.push_back(static_cast<dType>(k) + next_random());
                }
            }
        }
    }
    return data;
}

// A box `extent` wide in `n_features` dimensions, holding short chains of samples `spacing` apart and
// isolated noise. A third of the chains sit on the faces and in the corners of the box, where the
// neighbour search is clamped by the margin, and the chains run along a different axis each time so
// that every axis of the neighbour search is exercised.
//
// The spacing is what makes the fixture sensitive to the reach: consecutive members are neighbours,
// members two apart are not, and a spacing between one and two cell widths puts consecutive members
// two cells apart on some axes.
auto boxed_clusters(std::size_t n_features,
                    dType       extent,
                    dType       spacing,
                    std::size_t n_clusters,
                    std::size_t cluster_size,
                    std::size_t n_noise) -> std::vector<dType> {
    auto        data  = std::vector<dType>{};
    std::size_t state = 987654321;

    auto next_random = [&state]() {
        state = state * 1103515245 + 12345;
        return static_cast<dType>((state / 65536) % 1000) / 1000.0F;
    };

    for (std::size_t cluster = 0; cluster < n_clusters; ++cluster) {
        auto centre = std::vector<dType>(n_features);
        for (std::size_t axis = 0; axis < n_features; ++axis) {
            if (cluster % 3 == 0) {
                centre[axis] = (cluster / 3 + axis) % 2 == 0 ? dType{0} : extent;
            } else {
                centre[axis] = 0.1F * extent + 0.8F * extent * next_random();
            }
        }
        const auto chain_axis = cluster % n_features;
        const auto direction  = (cluster / n_features) % 2 == 0 ? dType{1} : dType{-1};

        for (std::size_t member = 0; member < cluster_size; ++member) {
            for (std::size_t axis = 0; axis < n_features; ++axis) {
                const auto offset = axis == chain_axis ? direction * static_cast<dType>(member) * spacing : dType{0};
                data.push_back(centre[axis] + offset);
            }
        }
    }

    for (std::size_t noise = 0; noise < n_noise; ++noise) {
        for (std::size_t axis = 0; axis < n_features; ++axis) {
            data.push_back(extent * next_random());
        }
    }

    return data;
}

// The same jittered grid in four dimensions, which is above the grid cache limit and therefore takes the
// tree path.
auto gapped_grid_4d(std::size_t n_side) -> std::vector<dType> {
    auto        data  = std::vector<dType>{};
    std::size_t state = 99991;

    auto next_random = [&state]() {
        state = state * 1103515245 + 12345;
        return static_cast<dType>((state / 65536) % 1000) / 1000.0F;
    };

    for (std::size_t i = 0; i < n_side; ++i) {
        for (std::size_t j = 0; j < n_side; ++j) {
            for (std::size_t k = 0; k < n_side; ++k) {
                for (std::size_t l = 0; l < n_side; ++l) {
                    data.push_back(static_cast<dType>(i) + next_random());
                    data.push_back(static_cast<dType>(j) + next_random());
                    data.push_back(static_cast<dType>(k) + next_random());
                    data.push_back(static_cast<dType>(l) + next_random());
                }
            }
        }
    }
    return data;
}

// The grid path is used up to three features; one and three dimensions must agree with the reference
// just like two do.
TEST(DBSCANTest, MatchesReferenceInOneDimension) {
    auto data = std::vector<dType>{0.0F, 0.1F, 0.2F, 0.25F, 1.0F, 1.1F, 3.0F, 3.05F, 3.1F, 3.15F, 10.0F};

    for (const auto min_samples : {std::size_t{1}, std::size_t{2}, std::size_t{4}}) {
        const auto expected = reference_dbscan(data, 1, 0.5F, min_samples);
        const auto actual   = Fixture::run_dbscan(data, 1, 0.5F, min_samples);

        ASSERT_EQ(actual.size(), expected.size());
        EXPECT_EQ(actual, expected) << "min_samples " << min_samples;
    }
}

TEST(DBSCANTest, MatchesReferenceInThreeDimensions) {
    auto       data       = gapped_grid_nd(/*n_side=*/6, /*n_features=*/3);  // 216 samples
    const auto n_features = std::size_t{3};
    const auto radius     = 1.05F;

    for (const auto min_samples : {std::size_t{2}, std::size_t{4}, std::size_t{7}}) {
        const auto expected = reference_dbscan(data, n_features, radius, min_samples);
        const auto actual   = Fixture::run_dbscan(data, n_features, radius, min_samples);

        ASSERT_EQ(actual.size(), expected.size());
        for (std::size_t sample_index = 0; sample_index < actual.size(); ++sample_index) {
            EXPECT_EQ(actual[sample_index] == 0, expected[sample_index] == 0)
                << "sample " << sample_index << " disagrees on being noise";
        }
        EXPECT_TRUE(Fixture::same_partition(actual, expected)) << "min_samples " << min_samples;
        EXPECT_EQ(actual, expected) << "min_samples " << min_samples;
    }
}

// Above three features the tree path is used. With one thread it runs the sequential frontier
// expansion, with several it runs the three parallel phases; both must give the same labels, and the
// same labels as the pruning-free reference.
TEST(DBSCANTest, TreePhasesMatchTheSequentialFrontierInFourDimensions) {
    auto       data       = gapped_grid_4d(/*n_side=*/4);  // 256 samples
    const auto n_features = std::size_t{4};
    const auto radius     = 1.05F;

    for (const auto min_samples : {std::size_t{2}, std::size_t{4}, std::size_t{7}}) {
        const auto expected = reference_dbscan(data, n_features, radius, min_samples);

#if defined(_OPENMP) && defined(THREADS_ENABLED) && THREADS_ENABLED == true
        const auto previous_threads = omp_get_max_threads();
        omp_set_num_threads(1);
#endif
        const auto frontier_labels = Fixture::run_dbscan(data, n_features, radius, min_samples);
#if defined(_OPENMP) && defined(THREADS_ENABLED) && THREADS_ENABLED == true
        omp_set_num_threads(4);
#endif
        const auto phase_labels = Fixture::run_dbscan(data, n_features, radius, min_samples);
#if defined(_OPENMP) && defined(THREADS_ENABLED) && THREADS_ENABLED == true
        omp_set_num_threads(previous_threads);
#endif
        EXPECT_EQ(frontier_labels, phase_labels) << "min_samples " << min_samples;
        EXPECT_EQ(frontier_labels, expected) << "min_samples " << min_samples;
    }
}

// The phases only split their loops above `min_parallel_samples` (1024 by default), so the 256-sample test above
// runs every phase on one thread. Lowering the threshold makes the third phase really run in parallel. A core
// sample that rewrote its own root's label raced with the other threads reading it: the value is the same, so
// only ThreadSanitizer sees it (run under TSan with Archer, OMP_NUM_THREADS=4); the labels are checked as well.
TEST(DBSCANTest, TreePhasesRunInParallelBelowTheDefaultThreshold) {
    auto       data       = gapped_grid_4d(/*n_side=*/4);  // 256 samples
    const auto n_features = std::size_t{4};
    const auto radius     = 1.05F;
    auto       indices    = Fixture::make_indices(data.size() / n_features);

#if defined(_OPENMP) && defined(THREADS_ENABLED) && THREADS_ENABLED == true
    const auto previous_threads = omp_get_max_threads();
    omp_set_num_threads(4);
#endif
    for (const auto min_samples : {std::size_t{2}, std::size_t{4}, std::size_t{7}}) {
        const auto expected = reference_dbscan(data, n_features, radius, min_samples);

        auto tree         = Fixture::make_kdtree(data, indices, n_features);
        using IndexerType = decltype(tree);

        const auto dbscan = ffcl::DBSCAN<IndexerType>(typename ffcl::DBSCAN<IndexerType>::Options()
                                                          .radius(radius)
                                                          .min_samples(min_samples)
                                                          .min_parallel_samples(1));
        EXPECT_EQ(dbscan.predict(std::move(tree)), expected) << "min_samples " << min_samples;
    }
#if defined(_OPENMP) && defined(THREADS_ENABLED) && THREADS_ENABLED == true
    omp_set_num_threads(previous_threads);
#endif
}

// No neighbourhood holds more than the largest `min_samples`, so every sample is noise. The parallel tree
// phases used to count against `min_samples + 1`, which wraps to 0 there and made every sample core.
TEST(DBSCANTest, TheLargestMinSamplesMakesEverySampleNoise) {
    auto       data        = gapped_grid_4d(/*n_side=*/3);
    const auto n_features  = std::size_t{4};
    const auto min_samples = std::numeric_limits<std::size_t>::max();
    const auto noise       = std::vector<std::size_t>(data.size() / n_features, 0);

#if defined(_OPENMP) && defined(THREADS_ENABLED) && THREADS_ENABLED == true
    const auto previous_threads = omp_get_max_threads();
    omp_set_num_threads(1);
#endif
    const auto frontier_labels = Fixture::run_dbscan(data, n_features, 1.05F, min_samples);
#if defined(_OPENMP) && defined(THREADS_ENABLED) && THREADS_ENABLED == true
    omp_set_num_threads(4);
#endif
    const auto phase_labels = Fixture::run_dbscan(data, n_features, 1.05F, min_samples);
    const auto grid_labels  = Fixture::run_dbscan(data, 2, 1.05F, min_samples);
#if defined(_OPENMP) && defined(THREADS_ENABLED) && THREADS_ENABLED == true
    omp_set_num_threads(previous_threads);
#endif
    EXPECT_EQ(frontier_labels, noise);
    EXPECT_EQ(phase_labels, noise);
    EXPECT_EQ(grid_labels, std::vector<std::size_t>(data.size() / 2, 0));
}

// A tree built over a subset of its samples view leaves the other samples out of every neighbourhood. The
// parallel phases used to walk the tree order as if it held every sample and read it past its end (a heap
// buffer overflow under ASan); the frontier silently labelled the left-out samples. Both paths refuse it now.
TEST(DBSCANTest, ATreeOverASubsetOfItsSamplesIsRefused) {
    auto       data       = gapped_grid_4d(/*n_side=*/3);
    const auto n_features = std::size_t{4};
    auto       indices    = Fixture::make_indices(data.size() / n_features / 2);

#if defined(_OPENMP) && defined(THREADS_ENABLED) && THREADS_ENABLED == true
    const auto previous_threads = omp_get_max_threads();
    for (const int n_threads : {1, 4}) {
        omp_set_num_threads(n_threads);
#else
    {
#endif
        auto tree         = Fixture::make_kdtree(data, indices, n_features);
        using IndexerType = decltype(tree);

        auto dbscan = ffcl::DBSCAN<IndexerType>(
            typename ffcl::DBSCAN<IndexerType>::Options().radius(1.05F).min_samples(2).min_parallel_samples(1));
        EXPECT_THROW(dbscan.predict(std::move(tree)), std::invalid_argument);
    }
#if defined(_OPENMP) && defined(THREADS_ENABLED) && THREADS_ENABLED == true
    omp_set_num_threads(previous_threads);
#endif
}

// A tree over no index of a non-empty samples view is the smallest subset: it is refused like any other, by
// DBSCAN<KDTree> and by TreeDBSCAN used directly, at two features and at four. The C++17 branch returned no label
// there and used to return one label per sample of the array (c4bfbfe); here it never labels samples it does not
// index. (An empty samples view is valid and gives no label.)
TEST(DBSCANTest, ATreeOverNoIndexOfItsSamplesIsRefused) {
    for (const std::size_t n_features : {std::size_t{2}, std::size_t{4}}) {
        auto       data    = std::vector<dType>(4 * n_features, 0.0f);
        auto       indices = std::vector<std::size_t>{};
        const auto samples = ffcl::make_samples_view(data, n_features);
        using Tree         = ffcl::datastruct::KDTree<std::span<std::size_t>, std::remove_cvref_t<decltype(samples)>>;

        const auto make_tree = [&] {
            return Tree(std::span<std::size_t>(indices), samples, Tree::Options().bucket_size(1).max_depth(4));
        };
        const auto options = ffcl::DBSCAN<Tree>::Options().radius(1.0f).min_samples(1);

        EXPECT_THROW(ffcl::DBSCAN<Tree>(options).predict(make_tree()), std::invalid_argument) << n_features;
        EXPECT_THROW(ffcl::dbscan::TreeDBSCAN<Tree>(options).predict(make_tree()), std::invalid_argument) << n_features;

        auto       no_data    = std::vector<dType>{};
        const auto no_samples = ffcl::make_samples_view(no_data, n_features);
        EXPECT_TRUE(ffcl::DBSCAN<Tree>(options).predict(no_samples).empty()) << n_features;
    }
}

// A whole dense cell is core without any distance computation, so a fixture that fits in a single
// cell must come out as one cluster with no noise.
TEST(DBSCANTest, DenseSingleCellIsOneCluster) {
    auto data = std::vector<dType>{};
    for (std::size_t i = 0; i < 100; ++i) {
        data.push_back(static_cast<dType>(i % 10) * 0.005F);
        data.push_back(static_cast<dType>(i / 10) * 0.005F);
    }

    const auto expected = reference_dbscan(data, 2, 1.0F, 5);
    const auto actual   = Fixture::run_dbscan(data, 2, 1.0F, 5);

    ASSERT_EQ(actual.size(), expected.size());
    EXPECT_EQ(Fixture::count_clusters(actual, std::size_t{0}), 1u);
    EXPECT_EQ(std::count(actual.begin(), actual.end(), std::size_t{0}), 0);
    EXPECT_EQ(actual, expected);
}

// A border point can be within the radius of two different clusters. It is not core itself (it only
// reaches one core point of each side), so it must join the cluster that the sequential scan reaches
// first, which is the one with the smaller core index.
TEST(DBSCANTest, BorderPointBetweenTwoClustersJoinsTheEarlierOne) {
    const auto n_features  = std::size_t{2};
    const auto radius      = 1.0F;
    const auto min_samples = std::size_t{3};

    // Two chains running away from each other, so the bridge point only reaches their innermost
    // samples and stays below the core threshold itself.
    auto data = std::vector<dType>{};
    for (std::size_t i = 0; i <= 10; ++i) {
        data.push_back(-0.1F * static_cast<dType>(i));
        data.push_back(0.0F);
    }
    data.push_back(0.99F);  // index 11: the border point
    data.push_back(0.0F);
    for (std::size_t i = 0; i <= 10; ++i) {
        data.push_back(1.98F + 0.1F * static_cast<dType>(i));
        data.push_back(0.0F);
    }

    const auto expected = reference_dbscan(data, n_features, radius, min_samples);
    const auto actual   = Fixture::run_dbscan(data, n_features, radius, min_samples);

    ASSERT_EQ(actual.size(), expected.size());
    EXPECT_NE(actual[11], 0u) << "the bridge point is a border point, not noise";
    EXPECT_EQ(actual[11], actual[0]) << "and it joins the first chain";
    EXPECT_NE(actual[0], actual[12]) << "the chains stay separate";
    EXPECT_EQ(actual, expected);
}

// The three ways the sparse grid finds the occupied neighbours of a cell have to agree with the
// all-pairs reference. Which one is used follows from the size of the grid: a table over every cell
// while the margin space has at most 2^16 cells, a table over the rows while the grid has at most 2^16
// rows, and a cursor walk over the sorted cells above that.
//
// A 3-D box of a few dozen cells per side: with radius 1 the cell side is 0.52, so the 40 unit box has
// 78 cells per axis and 82^3 = 551 000 margin cells, over the table limit, but only 82^2 = 6 724 rows.
TEST(DBSCANTest, MatchesReferenceInAThreeDimensionalBoxUsingTheRowTable) {
    const auto n_features  = std::size_t{3};
    const auto radius      = 1.0F;
    const auto min_samples = std::size_t{2};
    auto       data        = boxed_clusters(n_features, /*extent=*/40.0F, /*spacing=*/0.7F, 24, 8, 30);

    const auto expected = reference_dbscan(data, n_features, radius, min_samples);
    const auto actual   = Fixture::run_dbscan(data, n_features, radius, min_samples);

    ASSERT_EQ(actual.size(), expected.size());
    for (std::size_t sample_index = 0; sample_index < actual.size(); ++sample_index) {
        EXPECT_EQ(actual[sample_index] == 0, expected[sample_index] == 0)
            << "sample " << sample_index << " disagrees on being noise";
    }
    EXPECT_TRUE(Fixture::same_partition(actual, expected));
    EXPECT_EQ(actual, expected);
    EXPECT_GT(Fixture::count_clusters(actual, std::size_t{0}), 1u) << "the fixture must split";
    EXPECT_LT(std::count(actual.begin(), actual.end(), std::size_t{0}), actual.size()) << "and must not be all noise";
}

// A 3-D box hundreds of cells wide: with radius 0.5 the cell side is 0.26, so the 200 unit box has 770
// cells per axis and 774^2 = 599 000 rows, over the row limit. The cursor walk is used.
TEST(DBSCANTest, MatchesReferenceInAVeryWideThreeDimensionalBox) {
    const auto n_features  = std::size_t{3};
    const auto radius      = 0.5F;
    const auto min_samples = std::size_t{2};
    auto       data        = boxed_clusters(n_features, /*extent=*/200.0F, /*spacing=*/0.35F, 30, 8, 40);

    const auto expected = reference_dbscan(data, n_features, radius, min_samples);
    const auto actual   = Fixture::run_dbscan(data, n_features, radius, min_samples);

    ASSERT_EQ(actual.size(), expected.size());
    for (std::size_t sample_index = 0; sample_index < actual.size(); ++sample_index) {
        EXPECT_EQ(actual[sample_index] == 0, expected[sample_index] == 0)
            << "sample " << sample_index << " disagrees on being noise";
    }
    EXPECT_TRUE(Fixture::same_partition(actual, expected));
    EXPECT_EQ(actual, expected);
    EXPECT_GT(Fixture::count_clusters(actual, std::size_t{0}), 1u) << "the fixture must split";
    EXPECT_GT(std::count(actual.begin(), actual.end(), std::size_t{0}), 0) << "and must keep its noise";
}

// The same wide box in 2-D: 633^2 = 400 000 margin cells is over the table limit, but 633 rows is not,
// so the row table is used in two dimensions too.
TEST(DBSCANTest, MatchesReferenceInAVeryWideTwoDimensionalBox) {
    const auto n_features  = std::size_t{2};
    const auto radius      = 0.5F;
    const auto min_samples = std::size_t{2};
    auto       data        = boxed_clusters(n_features, /*extent=*/200.0F, /*spacing=*/0.35F, 30, 8, 40);

    const auto expected = reference_dbscan(data, n_features, radius, min_samples);
    const auto actual   = Fixture::run_dbscan(data, n_features, radius, min_samples);

    ASSERT_EQ(actual.size(), expected.size());
    for (std::size_t sample_index = 0; sample_index < actual.size(); ++sample_index) {
        EXPECT_EQ(actual[sample_index] == 0, expected[sample_index] == 0)
            << "sample " << sample_index << " disagrees on being noise";
    }
    EXPECT_TRUE(Fixture::same_partition(actual, expected));
    EXPECT_EQ(actual, expected);
    EXPECT_GT(Fixture::count_clusters(actual, std::size_t{0}), 1u) << "the fixture must split";
    EXPECT_GT(std::count(actual.begin(), actual.end(), std::size_t{0}), 0) << "and must keep its noise";
}

// A 3-D box of a few dozen cells per side with a threshold no thin neighbourhood can reach, so the
// "cannot reach min_samples" bound is used and most cells are skipped without a distance computation.
// The blobs are dense enough that their cells are core without one either.
TEST(DBSCANTest, MatchesReferenceWithADenseThresholdInAThreeDimensionalBox) {
    const auto n_features  = std::size_t{3};
    const auto radius      = 1.0F;
    const auto min_samples = std::size_t{12};
    auto       data        = boxed_clusters(n_features, /*extent=*/40.0F, /*spacing=*/0.05F, 40, 20, 40);

    const auto expected = reference_dbscan(data, n_features, radius, min_samples);
    const auto actual   = Fixture::run_dbscan(data, n_features, radius, min_samples);

    ASSERT_EQ(actual.size(), expected.size());
    for (std::size_t sample_index = 0; sample_index < actual.size(); ++sample_index) {
        EXPECT_EQ(actual[sample_index] == 0, expected[sample_index] == 0)
            << "sample " << sample_index << " disagrees on being noise";
    }
    EXPECT_TRUE(Fixture::same_partition(actual, expected));
    EXPECT_EQ(actual, expected);
}

// The grid shortcut must not change the meaning of min_samples, and it has to survive the whole
// parameter range the benchmarks use.
TEST(DBSCANTest, MatchesReferenceAcrossRadiiAndMinSamples) {
    auto       data       = gapped_grid(/*n_side=*/10);  // 100 samples
    const auto n_features = std::size_t{2};

    for (const auto radius : {0.6F, 1.05F, 1.6F}) {
        for (const auto min_samples : {std::size_t{1}, std::size_t{3}, std::size_t{8}}) {
            const auto expected = reference_dbscan(data, n_features, radius, min_samples);
            const auto actual   = Fixture::run_dbscan(data, n_features, radius, min_samples);

            ASSERT_EQ(actual.size(), expected.size());
            for (std::size_t sample_index = 0; sample_index < actual.size(); ++sample_index) {
                EXPECT_EQ(actual[sample_index] == 0, expected[sample_index] == 0)
                    << "radius " << radius << " min_samples " << min_samples << " sample " << sample_index;
            }
            EXPECT_TRUE(Fixture::same_partition(actual, expected))
                << "radius " << radius << " min_samples " << min_samples;
            EXPECT_EQ(actual, expected) << "radius " << radius << " min_samples " << min_samples;
        }
    }
}

// The dispatcher builds the structure itself. Its labels must be exactly the ones of the tree strategy over
// an indexer the caller built, whatever path the dispatcher takes: the grid for one to three features, the
// tree for four.
TEST(DBSCANTest, DispatcherSamplesFirstMatchesTheTreeIndexerFirst) {
    const auto radius      = 1.05F;
    const auto min_samples = std::size_t{4};

    auto data_1d = std::vector<dType>{};
    for (std::size_t i = 0; i < 60; ++i) {
        data_1d.push_back(static_cast<dType>(i % 7) + 0.01F * static_cast<dType>(i));
    }

    for (const auto n_features : {std::size_t{1}, std::size_t{2}, std::size_t{3}, std::size_t{4}}) {
        auto data = std::vector<dType>{};
        if (n_features == 1) {
            data = data_1d;
        } else {
            data = gapped_grid_nd(/*n_side=*/4, n_features);
        }

        auto indices = Fixture::make_indices(data.size() / n_features);
        auto indexer = Fixture::make_kdtree(data, indices, n_features);

        using IndexerType = decltype(indexer);
        auto tree_dbscan  = ffcl::DBSCAN<IndexerType>();
        tree_dbscan.set_options(typename ffcl::DBSCAN<IndexerType>::Options().radius(radius).min_samples(min_samples));

        auto dispatcher = ffcl::DBSCAN<>();
        dispatcher.set_options(ffcl::DBSCAN<>::Options().radius(static_cast<double>(radius)).min_samples(min_samples));

        const auto from_indexer = tree_dbscan.predict(std::move(indexer));
        const auto from_samples = dispatcher.predict(ffcl::make_samples_view(data, n_features));

        EXPECT_EQ(from_indexer, from_samples) << "n_features " << n_features;
    }
}

// The tree is only built when the grid cannot be used, so the samples-first entry point must also
// agree with the reference above three features.
TEST(DBSCANTest, SamplesFirstEntryPointMatchesTheReferenceInFourDimensions) {
    auto       data       = gapped_grid_4d(/*n_side=*/4);
    const auto n_features = std::size_t{4};

    const auto expected = reference_dbscan(data, n_features, 1.05F, 4);

    auto indices = Fixture::make_indices(data.size() / n_features);
    auto indexer = Fixture::make_kdtree(data, indices, n_features);

    using IndexerType = decltype(indexer);
    auto dbscan       = ffcl::DBSCAN<IndexerType>();
    dbscan.set_options(typename ffcl::DBSCAN<IndexerType>::Options().radius(1.05F).min_samples(4));

    const auto actual = dbscan.predict(ffcl::make_samples_view(data, n_features));

    ASSERT_EQ(actual.size(), expected.size());
    EXPECT_EQ(actual, expected);
}

// A compile-time feature count (and sample count) changes the types, not the clustering: the grid path (one to
// three features) and the tree path (four) must label every sample exactly as with run-time counts, through both
// entry points.
template <std::size_t NFeatures>
void expect_static_extents_match_dynamic(std::vector<dType> data) {
    const auto radius      = 1.05F;
    const auto min_samples = std::size_t{4};
    const auto n_samples   = data.size() / NFeatures;

    const auto predict_with = [&](auto&& indexer, const auto& samples) {
        using IndexerType = std::remove_cvref_t<decltype(indexer)>;
        auto dbscan       = ffcl::DBSCAN<IndexerType>();
        dbscan.set_options(typename ffcl::DBSCAN<IndexerType>::Options().radius(radius).min_samples(min_samples));
        return std::make_pair(dbscan.predict(samples), dbscan.predict(std::move(indexer)));
    };

    auto dynamic_indices = Fixture::make_indices(n_samples);
    const auto [dynamic_from_samples, dynamic_from_indexer] =
        predict_with(Fixture::make_kdtree(data, dynamic_indices, NFeatures), ffcl::make_samples_view(data, NFeatures));

    auto static_indices = Fixture::make_indices(n_samples);
    const auto [static_from_samples, static_from_indexer] =
        predict_with(Fixture::make_kdtree<NFeatures>(data, static_indices, NFeatures),
                     ffcl::make_samples_view<NFeatures>(data));

    EXPECT_EQ(dynamic_from_samples, dynamic_from_indexer) << "n_features " << NFeatures;
    EXPECT_EQ(static_from_samples, dynamic_from_samples) << "n_features " << NFeatures;
    EXPECT_EQ(static_from_indexer, dynamic_from_indexer) << "n_features " << NFeatures;
    EXPECT_EQ(dynamic_from_samples, reference_dbscan(data, NFeatures, radius, min_samples))
        << "n_features " << NFeatures;
}

TEST(DBSCANTest, StaticFeatureExtentGivesTheSameLabels) {
    auto data_1d = std::vector<dType>{};
    for (std::size_t i = 0; i < 60; ++i) {
        data_1d.push_back(static_cast<dType>(i % 7) + 0.01F * static_cast<dType>(i));
    }
    expect_static_extents_match_dynamic<1>(data_1d);
    expect_static_extents_match_dynamic<2>(gapped_grid_nd(/*n_side=*/5, 2));
    expect_static_extents_match_dynamic<3>(gapped_grid_nd(/*n_side=*/4, 3));
    expect_static_extents_match_dynamic<4>(gapped_grid_nd(/*n_side=*/4, 4));
}

// Both counts fixed at compile time: the samples-first entry point on the grid (2 features) and on the tree
// (4 features, where the grid path is discarded at compile time).
template <std::size_t NSamples, std::size_t NFeatures>
void expect_fully_static_view_matches_reference(std::vector<dType> data) {
    ASSERT_EQ(data.size(), NSamples * NFeatures);

    using SamplesType = ffcl::SamplesView<dType, NSamples, NFeatures>;
    using IndexerType = ffcl::datastruct::KDTree<std::span<std::size_t>, SamplesType>;

    auto dbscan = ffcl::DBSCAN<IndexerType>();
    dbscan.set_options(typename ffcl::DBSCAN<IndexerType>::Options().radius(1.05F).min_samples(4));

    EXPECT_EQ(dbscan.predict(SamplesType(data.data())), reference_dbscan(data, NFeatures, 1.05F, 4))
        << "n_samples " << NSamples << " n_features " << NFeatures;
}

TEST(DBSCANTest, FullyStaticViewMatchesTheReference) {
    expect_fully_static_view_matches_reference<25, 2>(gapped_grid_nd(/*n_side=*/5, 2));
    expect_fully_static_view_matches_reference<48, 4>(
        gapped_grid_nd(/*n_side=*/4, 4));  // the generator leaves gaps: 48 samples
}

// The dispatcher on a view with both counts fixed at compile time: the grid path (2 features) and the tree path
// (4 features), with its default tree options and with options of the tree it builds, a KDTree over a dynamic
// index span (`std::span<std::size_t>`) whatever the view's extents.
template <std::size_t NSamples, std::size_t NFeatures>
void expect_dispatcher_on_a_fully_static_view_matches_reference(std::vector<dType> data) {
    ASSERT_EQ(data.size(), NSamples * NFeatures);

    using SamplesType = ffcl::SamplesView<dType, NSamples, NFeatures>;
    using TreeType    = ffcl::datastruct::KDTree<std::span<std::size_t>, SamplesType>;

    auto dbscan = ffcl::DBSCAN<>();
    dbscan.set_options(ffcl::DBSCAN<>::Options().radius(1.05F).min_samples(4));
    const auto samples  = SamplesType(data.data());
    const auto expected = reference_dbscan(data, NFeatures, 1.05F, 4);

    EXPECT_EQ(dbscan.predict(samples), expected) << "n_samples " << NSamples << " n_features " << NFeatures;
    EXPECT_EQ(dbscan.predict(samples, typename TreeType::Options().bucket_size(3)), expected)
        << "n_samples " << NSamples << " n_features " << NFeatures;
}

TEST(DBSCANTest, DispatcherOnAFullyStaticViewMatchesTheReference) {
    expect_dispatcher_on_a_fully_static_view_matches_reference<25, 2>(gapped_grid_nd(/*n_side=*/5, 2));
    expect_dispatcher_on_a_fully_static_view_matches_reference<48, 4>(gapped_grid_nd(/*n_side=*/4, 4));
}

// The tree strategy runs over any radius index, a grid included. A grid answers its own radius or a narrower
// one: a wider radius used to miss every sample beyond the grid's reach, and is refused now.
TEST(DBSCANTest, TreeStrategyOverAGridRefusesAWiderRadius) {
    auto data    = std::vector<dType>{0.0F, 1.5F, 3.0F, 4.5F, 6.0F, 7.5F};
    auto samples = ffcl::SamplesView<dType>(data.data(), data.size(), 1);

    using GridType = ffcl::datastruct::grid::SparseGrid<decltype(samples)>;
    auto grid      = GridType{};
    ASSERT_TRUE(grid.build(samples, GridType::Options().radius(1.0F)));

    using Strategy = ffcl::dbscan::TreeDBSCAN<GridType>;
    // the grid's own radius and a narrower one match the definition
    for (const auto radius : {1.0F, 0.5F}) {
        EXPECT_EQ(Strategy(Strategy::Options().radius(radius).min_samples(0)).predict(grid),
                  reference_dbscan(data, 1, radius, 0))
            << "radius " << radius;
    }
    // at radius 2 the samples 1.5 apart form one cluster; the grid of radius 1 cannot see that
    EXPECT_THROW(Strategy(Strategy::Options().radius(2.0F).min_samples(0)).predict(grid), std::invalid_argument);
}

// The radius is a public field as well as a setter. Set on the field, it used to leave the squared radius the
// distance tests compare against at the default radius's: the clustering ran at radius 0.1.
TEST(DBSCANTest, ARadiusSetOnTheFieldActsAsTheSetter) {
    auto       data       = gapped_grid_4d(/*n_side=*/3);
    const auto n_features = std::size_t{4};
    auto       indices    = Fixture::make_indices(data.size() / n_features);

    const auto expected = reference_dbscan(data, n_features, 1.05F, 2);

    auto tree         = Fixture::make_kdtree(data, indices, n_features);
    using IndexerType = decltype(tree);
    auto options      = typename ffcl::DBSCAN<IndexerType>::Options().min_samples(2);
    options.radius_   = 1.05F;

    EXPECT_EQ(ffcl::DBSCAN<IndexerType>(options).predict(std::move(tree)), expected);
}

// A NaN, infinite or negative radius is a caller error. Zero stays valid: only coincident samples are
// neighbours then.
TEST(DBSCANTest, InvalidRadiiAreRejected) {
    auto       data       = std::vector<dType>{0.0f, 0.0f, 1.0f, 0.0f};
    const auto n_features = std::size_t{2};
    const auto samples    = ffcl::make_samples_view(data, n_features);

    auto indices      = Fixture::make_indices(2);
    auto indexer      = Fixture::make_kdtree(data, indices, n_features);
    using IndexerType = decltype(indexer);

    const auto invalid_radii =
        std::vector<dType>{-1.0f, std::numeric_limits<dType>::quiet_NaN(), std::numeric_limits<dType>::infinity()};

    for (const auto radius : invalid_radii) {
        auto dbscan = ffcl::DBSCAN<IndexerType>();
        dbscan.set_options(typename ffcl::DBSCAN<IndexerType>::Options().radius(radius).min_samples(1));

        EXPECT_THROW(dbscan.predict(samples), std::invalid_argument) << "samples-first radius " << radius;

        auto tree = Fixture::make_kdtree(data, indices, n_features);
        EXPECT_THROW(dbscan.predict(std::move(tree)), std::invalid_argument) << "indexer-first radius " << radius;
    }
}

// A float radius whose square rounds down: 0.3f * 0.3f is below the double square of 0.3f. The grid used to
// square in the feature type and the tree in double, so two samples exactly one radius apart were neighbours
// on one path and not on the other.
TEST(DBSCANTest, GridAndTreeAgreeAtExactlyOneRadius) {
    const auto radius = 0.3f;
    ASSERT_LT(static_cast<double>(radius * radius), static_cast<double>(radius) * static_cast<double>(radius));

    auto data_2d = std::vector<dType>{0.0f, 0.0f, radius, 0.0f};
    auto data_4d = std::vector<dType>{0.0f, 0.0f, 0.0f, 0.0f, radius, 0.0f, 0.0f, 0.0f};

    // the dispatcher: two features take the grid, four take the tree
    auto dbscan = ffcl::DBSCAN<>();
    dbscan.set_options(ffcl::DBSCAN<>::Options().radius(static_cast<double>(radius)).min_samples(1));

    const auto grid_labels = dbscan.predict(ffcl::make_samples_view(data_2d, 2));
    const auto tree_labels = dbscan.predict(ffcl::make_samples_view(data_4d, 4));

    ASSERT_EQ(grid_labels.size(), 2u);
    ASSERT_EQ(tree_labels.size(), 2u);
    EXPECT_NE(grid_labels[0], 0u);
    EXPECT_EQ(grid_labels[0], grid_labels[1]);
    EXPECT_EQ(grid_labels, tree_labels);
}

// `DBSCAN<>` takes a double radius and builds its structures with the radius in the samples' feature type. A
// radius above float's range used to convert to infinity, and the grid then derived an infinite cell width and
// cast its reach from inf / inf, which is undefined; a positive radius below float's smallest value rounded to
// zero, so duplicate samples stopped being neighbours. Both now behave as the radius says: everything is a
// neighbour of everything, or only the duplicates are. (Float distances are squared in float, so the samples
// stay close enough for their squares to be finite.)
TEST(DBSCANTest, ARadiusOutsideTheFeatureRangeKeepsItsMeaning) {
    auto data = std::vector<dType>{0.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 3.0f, 4.0f, 1.0e18f, -1.0e18f};

    for (const std::size_t n_features : {1, 2}) {
        const auto samples = ffcl::make_samples_view(data, n_features);
        for (const auto radius : {1.0e300, std::numeric_limits<double>::max(), 1.0e-60}) {
            for (const std::size_t min_samples : {0, 1}) {
                const auto expected = ffcl::oracles::dbscan(data, n_features, radius, min_samples);
                for (const std::size_t max_features : {0, 3}) {
                    auto dbscan = ffcl::DBSCAN<>(
                        ffcl::DBSCAN<>::Options().radius(radius).min_samples(min_samples).max_features(max_features));
                    EXPECT_EQ(dbscan.predict(samples), expected)
                        << n_features << " features, radius " << radius << ", min_samples " << min_samples
                        << ", max_features " << max_features;
                }
            }
        }
    }
    // the radii really are outside float's range: everything is one cluster, or only the duplicates are
    EXPECT_EQ(ffcl::oracles::dbscan(data, 2, 1.0e300, 1), (std::vector<std::size_t>{1, 1, 1, 1, 1}));
    EXPECT_EQ(ffcl::oracles::dbscan(data, 2, 1.0e-60, 1), (std::vector<std::size_t>{1, 1, 0, 0, 0}));
}

// An infinite grid radius cannot size the cells, so the grid is refused rather than built from inf / inf.
TEST(DBSCANTest, AGridOfInfiniteRadiusIsRefused) {
    auto       data    = std::vector<dType>{0.0f, 0.0f, 1.0f, 1.0f, 2.0f, 2.0f};
    const auto samples = ffcl::make_samples_view(data, 2);
    using GridType     = ffcl::datastruct::grid::SparseGrid<std::remove_cvref_t<decltype(samples)>>;

    auto grid = GridType{};
    EXPECT_FALSE(grid.build(samples, GridType::Options().radius(std::numeric_limits<dType>::infinity())));

    auto dbscan = ffcl::DBSCAN<GridType>(ffcl::DBSCAN<GridType>::Options().min_samples(1));
    EXPECT_THROW(dbscan.predict(samples, GridType::Options().radius(std::numeric_limits<dType>::infinity())),
                 std::invalid_argument);
}

// Two samples at the extremes of the float range give a grid extent no 64-bit key can hold. The grid path
// must decline and the tree path must label the data instead of casting an out-of-range cell count.
TEST(DBSCANTest, HugeExtentFallsBackToTheTreePath) {
    const auto maximum = std::numeric_limits<dType>::max();
    auto       data    = std::vector<dType>{-maximum, 0.0f, maximum, 0.0f};

    const auto labels = Fixture::run_dbscan(data, 2, 0.5f, 1);

    ASSERT_EQ(labels.size(), 2u);
    EXPECT_EQ(labels[0], 0u);
    EXPECT_EQ(labels[1], 0u);
}

// `max_features` and `min_parallel_samples` only choose how the labels are computed (grid or tree, the
// sequential frontier or the parallel phases), never which labels come out: every combination gives the
// oracle's labels, through the runtime dispatcher, the tree strategy from samples and the grid strategy from
// samples, in float and double. Port of the C++17 test a186a99.
template <typename T>
void expect_strategy_options_never_change_the_labels() {
    for (const std::size_t n_features : {1u, 2u, 3u, 4u}) {
        auto       data    = ffcl::oracles::lattice_samples<T>(300, n_features, std::uint64_t{900} + n_features);
        const auto samples = ffcl::make_samples_view(data, n_features);
        using Samples      = std::remove_cvref_t<decltype(samples)>;
        using Tree         = ffcl::datastruct::KDTree<std::span<std::size_t>, Samples>;
        using Grid         = ffcl::datastruct::grid::SparseGrid<Samples>;

        // a few neighbours per sample on average at each feature count: clusters and noise both
        const auto radius =
            ffcl::oracles::off_lattice_radius(std::array<std::size_t, 4>{0, 12, 72, 180}[n_features - 1]);
        const auto expected = ffcl::oracles::dbscan(data, n_features, radius, 3);
        ASSERT_GT(std::ranges::max(expected), 2u) << n_features << " features: the dataset must have clusters";
        ASSERT_GT(std::ranges::count(expected, 0u), 0) << n_features << " features: the dataset must have noise";

        for (const std::size_t max_features : {0u, 1u, 3u, 8u}) {
            for (const auto min_parallel_samples : {std::size_t{0}, std::size_t{1}, std::size_t{1} << 30}) {
                const auto context = std::string{"features "} + std::to_string(n_features) + ", max_features " +
                                     std::to_string(max_features) + ", min_parallel_samples " +
                                     std::to_string(min_parallel_samples);

                EXPECT_EQ(ffcl::DBSCAN<>(ffcl::DBSCAN<>::Options()
                                             .radius(radius)
                                             .min_samples(3)
                                             .max_features(max_features)
                                             .min_parallel_samples(min_parallel_samples))
                              .predict(samples),
                          expected)
                    << "DBSCAN<>, " << context;
                EXPECT_EQ(ffcl::DBSCAN<Tree>(typename ffcl::DBSCAN<Tree>::Options()
                                                 .radius(static_cast<T>(radius))
                                                 .min_samples(3)
                                                 .max_features(max_features)
                                                 .min_parallel_samples(min_parallel_samples))
                              .predict(samples),
                          expected)
                    << "DBSCAN<KDTree>, " << context;

                if (n_features <= max_features) {
                    EXPECT_EQ(
                        ffcl::DBSCAN<Grid>(
                            ffcl::dbscan::GridOptions().min_samples(3).min_parallel_samples(min_parallel_samples))
                            .predict(
                                samples,
                                typename Grid::Options().radius(static_cast<T>(radius)).max_features(max_features)),
                        expected)
                        << "DBSCAN<SparseGrid>, " << context;
                }
            }
        }
    }
}

TEST(DBSCANTest, StrategyOptionsNeverChangeTheLabelsForFloatFeatures) {
    expect_strategy_options_never_change_the_labels<float>();
}

TEST(DBSCANTest, StrategyOptionsNeverChangeTheLabelsForDoubleFeatures) {
    expect_strategy_options_never_change_the_labels<double>();
}

}  // namespace
