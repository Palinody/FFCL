#include <gtest/gtest.h>

#include "ffcl/dbscan/DBSCAN.hpp"

#include "ffcl/datastruct/grid/GridIndexer.hpp"

#include "base_fixtures/ClusteringFixtures.hpp"
#include "base_fixtures/OracleFixtures.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#if defined(_OPENMP) && defined(THREADS_ENABLED) && THREADS_ENABLED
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

#if defined(_OPENMP) && defined(THREADS_ENABLED) && THREADS_ENABLED
        const auto previous_threads = omp_get_max_threads();
        omp_set_num_threads(1);
#endif
        const auto frontier_labels = Fixture::run_dbscan(data, n_features, radius, min_samples);
#if defined(_OPENMP) && defined(THREADS_ENABLED) && THREADS_ENABLED
        omp_set_num_threads(4);
#endif
        const auto phase_labels = Fixture::run_dbscan(data, n_features, radius, min_samples);
#if defined(_OPENMP) && defined(THREADS_ENABLED) && THREADS_ENABLED
        omp_set_num_threads(previous_threads);
#endif
        EXPECT_EQ(frontier_labels, phase_labels) << "min_samples " << min_samples;
        EXPECT_EQ(frontier_labels, expected) << "min_samples " << min_samples;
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

// The samples-first entry point builds the indexer itself, and only when the grid cannot be used. It
// must produce exactly the labels of the indexer-first entry point, on the grid path (one to three
// features) and on the tree path (four features).
TEST(DBSCANTest, SamplesFirstEntryPointMatchesTheIndexerFirstOne) {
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
        auto dbscan       = ffcl::DBSCAN<IndexerType>();
        dbscan.set_options(typename ffcl::DBSCAN<IndexerType>::Options().radius(radius).min_samples(min_samples));

        const auto from_indexer = dbscan.predict(std::move(indexer));
        const auto from_samples = dbscan.predict(data.begin(), data.end(), n_features);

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

    const auto actual = dbscan.predict(data.begin(), data.end(), n_features);

    ASSERT_EQ(actual.size(), expected.size());
    EXPECT_EQ(actual, expected);
}

// ------------------------------------------------------------------------------------------------
//  Against a brute-force oracle, every feature count and feature type
// ------------------------------------------------------------------------------------------------

namespace Oracle = ffcl::oracle;

// A radius whose square is 1/512 away from every lattice squared distance (multiples of 1/256), so no
// sample sits on the boundary.
template <typename T>
auto lattice_radius(double squared_radius) -> T {
    if constexpr (std::is_floating_point_v<T>) {
        return static_cast<T>(std::sqrt(std::floor(squared_radius * 256.0) / 256.0 + 1.0 / 512.0));
    } else {
        return static_cast<T>(std::ceil(std::sqrt(squared_radius)));
    }
}

template <typename T>
auto dbscan_from_samples(std::vector<T>& data, std::size_t n_features, T radius, std::size_t min_samples)
    -> std::vector<std::size_t> {
    using TreeType = Oracle::TreeType<T>;

    auto dbscan =
        ffcl::DBSCAN<TreeType>(typename ffcl::DBSCAN<TreeType>::Options().radius(radius).min_samples(min_samples));
    return dbscan.predict(data.begin(), data.end(), n_features);
}

template <typename T>
auto dbscan_from_tree(std::vector<T>&                              data,
                      std::size_t                                  n_features,
                      T                                            radius,
                      std::size_t                                  min_samples,
                      const typename Oracle::TreeType<T>::Options& tree_options) -> std::vector<std::size_t> {
    using TreeType = Oracle::TreeType<T>;

    auto indices = Fixture::make_indices(data.size() / n_features);
    auto tree    = Oracle::make_tree(data, indices, n_features, tree_options);

    auto dbscan = ffcl::DBSCAN<TreeType>();
    dbscan.set_options(typename ffcl::DBSCAN<TreeType>::Options().radius(radius).min_samples(min_samples));
    return dbscan.predict(std::move(tree));
}

// The labels, not only the partition: the cluster numbering and the border assignment are part of the
// documented behaviour ("label 0 is noise", clusters in discovery order, a border sample joins the first
// cluster that reaches it). The grid path covers 1 to 3 features, the tree path 4 and more, 17 being
// above the largest unrolled distance kernel. min_samples 0 makes every sample core.
template <typename T>
void expect_dbscan_matches_oracle() {
    for (const std::size_t n_features : {1u, 2u, 3u, 4u, 5u, 8u, 17u}) {
        auto data = Oracle::lattice_samples<T>(300, n_features, static_cast<std::uint32_t>(500 + n_features), 16);

        for (const auto relative_squared_radius : {0.004, 0.02, 0.06}) {
            const auto radius =
                std::is_floating_point_v<T>
                    ? lattice_radius<T>(relative_squared_radius * static_cast<double>(n_features))
                    : lattice_radius<T>(relative_squared_radius * 6400.0 * static_cast<double>(n_features));

            for (const std::size_t min_samples : {0u, 1u, 3u, 10u}) {
                const auto expected = Oracle::dbscan(data, n_features, static_cast<double>(radius), min_samples);

                const auto context = std::string{"features "} + std::to_string(n_features) + ", radius " +
                                     std::to_string(static_cast<double>(radius)) + ", min_samples " +
                                     std::to_string(min_samples);

                EXPECT_EQ(dbscan_from_samples(data, n_features, radius, min_samples), expected)
                    << "samples entry point, " << context;

                EXPECT_EQ(dbscan_from_tree(data,
                                           n_features,
                                           radius,
                                           min_samples,
                                           Oracle::tree_options<T>(Oracle::AxisPolicy::highest_variance,
                                                                   Oracle::SplitPolicy::quickselect_median,
                                                                   16)),
                          expected)
                    << "indexer entry point, " << context;
            }
        }
    }
}

TEST(DBSCANTest, MatchesTheOracleForFloatFeatures) {
    expect_dbscan_matches_oracle<float>();
}

TEST(DBSCANTest, MatchesTheOracleForDoubleFeatures) {
    expect_dbscan_matches_oracle<double>();
}

// The README: "Any coherent value type works, integers as well as float or double", and integral
// features are ranked by the (squared) Manhattan distance. So an integer radius is a Manhattan radius,
// on the grid path as well as on the tree path.
TEST(DBSCANTest, MatchesTheManhattanOracleForIntegerFeatures) {
    using T = std::int32_t;

    for (const std::size_t n_features : {1u, 2u, 3u, 4u, 5u}) {
        auto data = Oracle::lattice_samples<T>(250, n_features, static_cast<std::uint32_t>(600 + n_features), 40);

        for (const T radius : {T{2}, T{5}, T{12}}) {
            for (const std::size_t min_samples : {0u, 2u, 6u}) {
                const auto expected = Oracle::dbscan(data, n_features, static_cast<double>(radius), min_samples);

                EXPECT_EQ(dbscan_from_samples(data, n_features, radius, min_samples), expected)
                    << "features " << n_features << ", radius " << radius << ", min_samples " << min_samples;
            }
        }
    }
}

// The tree path does not depend on the tree: every axis policy, splitting rule and leaf size gives the
// oracle's labels.
TEST(DBSCANTest, TreePathMatchesTheOracleForEveryTreeConfiguration) {
    for (const std::size_t n_features : {4u, 6u}) {
        auto data = Oracle::lattice_samples<float>(250, n_features, static_cast<std::uint32_t>(700 + n_features), 16);
        const auto radius = lattice_radius<float>(0.04 * static_cast<double>(n_features));

        const auto expected = Oracle::dbscan(data, n_features, static_cast<double>(radius), 3);

        for (const auto axis : Oracle::kAxisPolicies) {
            for (const auto split : Oracle::kSplitPolicies) {
                for (const std::size_t bucket_size : {1u, 5u, 1000u}) {
                    EXPECT_EQ(dbscan_from_tree(data,
                                               n_features,
                                               radius,
                                               3,
                                               Oracle::tree_options<float>(axis, split, bucket_size)),
                              expected)
                        << "features " << n_features << ", " << Oracle::to_string(axis) << ", "
                        << Oracle::to_string(split) << ", bucket " << bucket_size;
                }
            }
        }
    }
}

// No sample is strictly within a radius of zero, not even of itself: everything is noise, whatever
// min_samples is.
TEST(DBSCANTest, RadiusZeroLabelsEverythingAsNoise) {
    for (const std::size_t n_features : {2u, 5u}) {
        auto data = Oracle::lattice_samples<float>(100, n_features, 3, 4);  // many exact duplicates

        for (const std::size_t min_samples : {0u, 1u, 5u}) {
            const auto labels = dbscan_from_samples(data, n_features, 0.0F, min_samples);

            EXPECT_EQ(labels, std::vector<std::size_t>(100, 0))
                << "features " << n_features << ", min_samples " << min_samples;
        }
    }
}

// The options are taken from the constructor as well as from set_options, and the documented defaults
// (radius 0.1, min_samples 5) are what a default-constructed DBSCAN uses.
TEST(DBSCANTest, ConstructorOptionsAndDefaultsAreApplied) {
    using TreeType = Oracle::TreeType<float>;

    auto data = Oracle::lattice_samples<float>(400, 2, 8, 64);  // coordinates in [0, 4), 1/16 apart

    const auto explicit_defaults = dbscan_from_samples(data, 2, 0.1F, 5);
    EXPECT_EQ(explicit_defaults, Oracle::dbscan(data, 2, static_cast<double>(0.1F), 5));

    auto defaulted = ffcl::DBSCAN<TreeType>();
    EXPECT_EQ(defaulted.predict(data.begin(), data.end(), 2), explicit_defaults);

    const auto radius = lattice_radius<float>(0.05);

    auto constructed = ffcl::DBSCAN<TreeType>(typename ffcl::DBSCAN<TreeType>::Options().radius(radius).min_samples(2));
    EXPECT_EQ(constructed.predict(data.begin(), data.end(), 2),
              Oracle::dbscan(data, 2, static_cast<double>(radius), 2));

    // and set_options replaces both
    constructed.set_options(typename ffcl::DBSCAN<TreeType>::Options().radius(radius).min_samples(6));
    EXPECT_EQ(constructed.predict(data.begin(), data.end(), 2),
              Oracle::dbscan(data, 2, static_cast<double>(radius), 6));
}

// Above `kMinParallelSamples` (1024) samples every path runs its parallel loops: the labels must not
// depend on the thread count, on the grid path (2 and 3 features) or on the tree path (5 features).
TEST(DBSCANTest, LabelsDoNotDependOnTheThreadCount) {
    for (const std::size_t n_features : {2u, 3u, 5u}) {
        auto data = Oracle::lattice_samples<float>(1500, n_features, static_cast<std::uint32_t>(800 + n_features), 32);
        const auto radius = lattice_radius<float>(0.01 * static_cast<double>(n_features) * 4.0);

        const auto run_with_threads = [&](int n_threads) {
#if defined(_OPENMP) && defined(THREADS_ENABLED) && THREADS_ENABLED
            const auto previous_threads = omp_get_max_threads();
            omp_set_num_threads(n_threads);
#else
            (void)n_threads;
#endif
            const auto labels = dbscan_from_samples(data, n_features, radius, 4);
#if defined(_OPENMP) && defined(THREADS_ENABLED) && THREADS_ENABLED
            omp_set_num_threads(previous_threads);
#endif
            return labels;
        };
        const auto one_thread = run_with_threads(1);

        EXPECT_EQ(one_thread, Oracle::dbscan(data, n_features, static_cast<double>(radius), 4))
            << "features " << n_features;
        EXPECT_EQ(run_with_threads(4), one_thread) << "features " << n_features;
    }
}

// predict(Indexer&&) documents that the client may index a subset of the dataset and gets "a
// std::vector<LabelType> that has the same length as the input index range". Only the indexed samples
// are clustered, and only among themselves.
TEST(DBSCANTest, IndexerOverASubsetClustersOnlyTheIndexedSamples) {
    using TreeType = Oracle::TreeType<float>;

    // samples 0-3: a dense square; samples 4-7: another dense square, not indexed
    auto data = Fixture::two_blobs();

    for (const std::size_t n_features : {2u}) {
        auto indices = Fixture::make_indices(4);
        auto tree    = TreeType(indices.begin(), indices.end(), data.begin(), data.end(), n_features);

        auto dbscan = ffcl::DBSCAN<TreeType>();
        dbscan.set_options(typename ffcl::DBSCAN<TreeType>::Options().radius(2.0F).min_samples(1));

        const auto labels = dbscan.predict(std::move(tree));

        EXPECT_EQ(labels.size(), 4u) << "one label per indexed sample";
        EXPECT_EQ(Fixture::count_clusters(labels, std::size_t{0}), 1u)
            << "the samples that are not indexed must not form a cluster";
    }
}

// An index over no sample of a non-empty dataset has no label to return. Its empty tree order used to be
// read as "no tree order available", so the whole sample array was clustered instead: one label per sample
// of the array came back, and the grid shortcut even put the four samples of a square into one cluster.
TEST(DBSCANTest, IndexerOverNoSampleReturnsNoLabel) {
    using TreeType = Oracle::TreeType<float>;

    auto data = Fixture::two_blobs();

    // two features take the grid shortcut for a whole-dataset index, four the tree path
    for (const std::size_t n_features : {2u, 4u}) {
        auto indices = std::vector<std::size_t>{};
        auto tree    = TreeType(indices.begin(), indices.end(), data.begin(), data.end(), n_features);

        const auto options = typename ffcl::DBSCAN<TreeType>::Options().radius(20.0F).min_samples(1);

        EXPECT_TRUE(ffcl::DBSCAN<TreeType>(options).predict(tree).empty()) << "features " << n_features;
        EXPECT_TRUE(ffcl::dbscan::TreeDBSCAN<TreeType>(options).predict(tree).empty()) << "features " << n_features;
    }
}

// Runs `run` with one thread and with four, so both tree algorithms (the frontier and the phases) and
// both grid schedules are exercised, and checks that they agree. Returns the one-thread labels.
template <typename Run>
auto labels_with_one_and_four_threads(const Run& run) -> std::vector<std::size_t> {
#if defined(_OPENMP) && defined(THREADS_ENABLED) && THREADS_ENABLED
    const auto previous_threads = omp_get_max_threads();
    omp_set_num_threads(1);
    const auto one_thread = run();
    omp_set_num_threads(4);
    const auto four_threads = run();
    omp_set_num_threads(previous_threads);
    EXPECT_EQ(one_thread, four_threads);
    return one_thread;
#else
    return run();
#endif
}

// A subset of a larger dataset, scattered through it: the labels are those of the indexed samples
// clustered alone, in ascending sample index, on what would be the grid path (2 features) and on the tree
// path (5 features), whatever order the index array is in.
TEST(DBSCANTest, IndexerOverASubsetMatchesTheSubsetClusteredAlone) {
    using TreeType = Oracle::TreeType<float>;

    for (const std::size_t n_features : {2u, 5u}) {
        auto data = Oracle::lattice_samples<float>(600, n_features, static_cast<std::uint32_t>(900 + n_features), 16);
        const auto n_samples = data.size() / n_features;
        const auto radius    = lattice_radius<float>(0.03 * static_cast<double>(n_features));

        // every third sample, listed in descending order
        auto subset = std::vector<std::size_t>{};
        for (std::size_t sample_index = 0; sample_index < n_samples; sample_index += 3) {
            subset.push_back(sample_index);
        }
        auto subset_data = std::vector<float>{};
        for (const auto sample_index : subset) {
            subset_data.insert(subset_data.end(),
                               data.begin() + static_cast<std::ptrdiff_t>(sample_index * n_features),
                               data.begin() + static_cast<std::ptrdiff_t>((sample_index + 1) * n_features));
        }
        for (const std::size_t min_samples : {0u, 2u, 5u}) {
            const auto expected = Oracle::dbscan(subset_data, n_features, static_cast<double>(radius), min_samples);

            const auto labels = labels_with_one_and_four_threads([&] {
                auto indices = std::vector<std::size_t>(subset.rbegin(), subset.rend());
                auto tree    = TreeType(indices.begin(), indices.end(), data.begin(), data.end(), n_features);

                auto dbscan = ffcl::DBSCAN<TreeType>(
                    typename ffcl::DBSCAN<TreeType>::Options().radius(radius).min_samples(min_samples));
                return dbscan.predict(std::move(tree));
            });
            EXPECT_EQ(labels, expected) << "features " << n_features << ", min_samples " << min_samples;
        }
    }
}

// The tree strategy used directly, without the dispatcher, follows the same subset rule (a mutation that
// made it cluster the whole sample array survived every other test).
TEST(DBSCANTest, TreeStrategyOverASubsetClustersOnlyTheIndexedSamples) {
    using TreeType = Oracle::TreeType<float>;

    const auto n_features = std::size_t{4};
    auto       data       = Oracle::lattice_samples<float>(400, n_features, 913, 16);
    const auto radius     = lattice_radius<float>(0.03 * static_cast<double>(n_features));

    // every other sample, listed in descending order
    auto indices     = std::vector<std::size_t>{};
    auto subset_data = std::vector<float>{};
    for (std::size_t sample_index = 0; sample_index < data.size() / n_features; sample_index += 2) {
        indices.insert(indices.begin(), sample_index);
        subset_data.insert(subset_data.end(),
                           data.begin() + static_cast<std::ptrdiff_t>(sample_index * n_features),
                           data.begin() + static_cast<std::ptrdiff_t>((sample_index + 1) * n_features));
    }
    const auto expected = Oracle::dbscan(subset_data, n_features, static_cast<double>(radius), 2);

    const auto labels = labels_with_one_and_four_threads([&] {
        auto tree = TreeType(indices.begin(), indices.end(), data.begin(), data.end(), n_features);
        return ffcl::dbscan::TreeDBSCAN<TreeType>(
                   ffcl::dbscan::TreeDBSCAN<TreeType>::Options().radius(radius).min_samples(2))
            .predict(tree);
    });
    EXPECT_EQ(labels, expected);
}

// Two samples exactly `radius` apart along one axis, in 2-D (the grid path) and in 4-D (the tree path,
// the same geometry padded with zeros), for radii whose float square rounds down as well as up. Both
// paths widen the float squared distance to double and compare it strictly against the radius squared
// in double, so they agree, through either entry point and with one or several threads: the pair is
// one cluster exactly when `radius * radius` rounds down in float.
TEST(DBSCANTest, GridAndTreeAgreeOnASampleExactlyOneRadiusAway) {
    using TreeType = Oracle::TreeType<float>;

    const auto labels_of_the_pair = [](std::size_t n_features, float radius, bool from_samples) {
        return labels_with_one_and_four_threads([&] {
            auto data        = std::vector<float>(2 * n_features, 0.0F);
            data[n_features] = radius;

            auto dbscan =
                ffcl::DBSCAN<TreeType>(typename ffcl::DBSCAN<TreeType>::Options().radius(radius).min_samples(1));
            if (from_samples) {
                return dbscan.predict(data.begin(), data.end(), n_features);
            }
            auto indices = Fixture::make_indices(2);
            return dbscan.predict(TreeType(indices.begin(), indices.end(), data.begin(), data.end(), n_features));
        });
    };

    for (const float radius : {0.1F, 0.3F, 0.7F, 1.1F, 1.3F, 2.2F, 3.3F, 1e-3F, 1e3F}) {
        const auto float_square = radius * radius;
        const bool within =
            static_cast<double>(float_square) < static_cast<double>(radius) * static_cast<double>(radius);
        const auto expected = within ? std::vector<std::size_t>{1, 1} : std::vector<std::size_t>{0, 0};

        for (const bool from_samples : {true, false}) {
            const auto grid = labels_of_the_pair(2, radius, from_samples);
            const auto tree = labels_of_the_pair(4, radius, from_samples);

            EXPECT_EQ(grid, tree) << "radius " << radius << ", from samples " << from_samples;
            EXPECT_EQ(grid, expected) << "radius " << radius << ", from samples " << from_samples;
        }
    }
}

// A negative, NaN or infinite radius has no meaning: both entry points refuse it.
TEST(DBSCANTest, ANonFiniteOrNegativeRadiusIsRejected) {
    using TreeType = Oracle::TreeType<float>;

    for (const float radius :
         {-1.0F, std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::infinity()}) {
        auto data    = std::vector<float>{0.0F, 0.0F, 1.0F, 0.0F};
        auto indices = Fixture::make_indices(2);

        const auto dbscan = ffcl::DBSCAN<TreeType>(typename ffcl::DBSCAN<TreeType>::Options().radius(radius));

        EXPECT_THROW(dbscan.predict(data.begin(), data.end(), 2), std::invalid_argument) << "radius " << radius;
        EXPECT_THROW(dbscan.predict(TreeType(indices.begin(), indices.end(), data.begin(), data.end(), 2)),
                     std::invalid_argument)
            << "radius " << radius;
    }
    using IntTreeType = Oracle::TreeType<std::int32_t>;
    auto data         = std::vector<std::int32_t>{0, 0, 1, 0};

    const auto dbscan = ffcl::DBSCAN<IntTreeType>(typename ffcl::DBSCAN<IntTreeType>::Options().radius(-1));
    EXPECT_THROW(dbscan.predict(data.begin(), data.end(), 2), std::invalid_argument);
}

// The default radius is 0.1 for floating-point features. An integral type cannot hold it, and it used to
// truncate to 0, which makes every sample noise: the integral default is 1, under which duplicates are
// neighbours.
TEST(DBSCANTest, TheDefaultRadiusIsMeaningfulForIntegralFeatures) {
    using IntTreeType = Oracle::TreeType<std::int32_t>;

    EXPECT_EQ(typename ffcl::DBSCAN<Oracle::TreeType<float>>::Options().radius_, 0.1F);
    EXPECT_EQ(typename ffcl::DBSCAN<Oracle::TreeType<double>>::Options().radius_, 0.1);
    EXPECT_EQ(typename ffcl::DBSCAN<IntTreeType>::Options().radius_, 1);

    // six copies of one sample and one other sample: the copies are a cluster, the other one is noise
    auto data = std::vector<std::int32_t>{3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 4, 3};

    const auto dbscan = ffcl::DBSCAN<IntTreeType>();
    EXPECT_EQ(dbscan.predict(data.begin(), data.end(), 2), (std::vector<std::size_t>{1, 1, 1, 1, 1, 1, 0}));
}

// `DBSCAN<>` has no indexer type: it picks the structure from the dataset. It must produce exactly the
// labels of the indexer-first entry point, on the grid path (two features) and on the tree path (five).
TEST(DBSCANTest, RuntimeDispatchMatchesTheIndexerStrategy) {
    using GridIndexerType = ffcl::datastruct::grid::GridIndexer<std::vector<float>::iterator>;

    for (const std::size_t n_features : {2u, 5u}) {
        auto data = Oracle::lattice_samples<float>(300, n_features, static_cast<std::uint32_t>(400 + n_features), 16);
        const auto radius = lattice_radius<float>(0.02 * static_cast<double>(n_features));

        const auto expected = Oracle::dbscan(data, n_features, static_cast<double>(radius), 3);

        auto dbscan = ffcl::DBSCAN<>();
        dbscan.set_options(ffcl::DBSCAN<>::Options<float>().radius(radius).min_samples(3));

        EXPECT_EQ(dbscan.predict(data.begin(), data.end(), n_features), expected) << "features " << n_features;

        // the grid indexer-first call site, built by the client, for the feature counts the grid handles
        if (n_features <= 3) {
            const auto grid =
                GridIndexerType(data.begin(), data.end(), n_features, GridIndexerType::Options().radius(radius));

            auto from_grid =
                ffcl::DBSCAN<GridIndexerType>(ffcl::DBSCAN<GridIndexerType>::Options().radius(radius).min_samples(3));
            EXPECT_EQ(from_grid.predict(grid), expected) << "grid indexer, features " << n_features;

            // and the specialised strategy used directly, without the dispatcher
            auto grid_dbscan = ffcl::dbscan::GridDBSCAN<GridIndexerType>(
                ffcl::dbscan::GridDBSCAN<GridIndexerType>::Options().min_samples(3));
            EXPECT_EQ(grid_dbscan.predict(grid), expected) << "GridDBSCAN, features " << n_features;
        }
    }
}

// The tree strategy is usable directly too, over the same indexer.
TEST(DBSCANTest, TreeStrategyIsUsableDirectly) {
    using TreeType = Oracle::TreeType<float>;

    auto       data       = Oracle::lattice_samples<float>(300, 5, 77, 16);
    const auto n_features = std::size_t{5};
    const auto radius     = lattice_radius<float>(0.02 * static_cast<double>(n_features));

    auto indices = Fixture::make_indices(data.size() / n_features);
    auto tree    = TreeType(indices.begin(), indices.end(), data.begin(), data.end(), n_features);

    auto tree_dbscan =
        ffcl::dbscan::TreeDBSCAN<TreeType>(ffcl::dbscan::TreeDBSCAN<TreeType>::Options().radius(radius).min_samples(3));

    EXPECT_EQ(tree_dbscan.predict(tree), Oracle::dbscan(data, n_features, static_cast<double>(radius), 3));
}

// A grid's cells are sized from its radius, so a DBSCAN radius that differs would silently miss
// neighbours: it is rejected instead.
TEST(DBSCANTest, AGridRadiusThatDiffersFromTheDbscanRadiusIsRejected) {
    using GridIndexerType = ffcl::datastruct::grid::GridIndexer<std::vector<float>::iterator>;

    auto data = std::vector<float>{0.0F, 0.0F, 0.1F, 0.0F, 0.2F, 0.0F};

    const auto grid = GridIndexerType(data.begin(), data.end(), 2, GridIndexerType::Options().radius(0.5F));

    const auto dbscan =
        ffcl::DBSCAN<GridIndexerType>(ffcl::DBSCAN<GridIndexerType>::Options().radius(0.6F).min_samples(1));

    EXPECT_THROW(dbscan.predict(grid), std::invalid_argument);

    // an unset radius adopts the index's own
    const auto defaulted = ffcl::DBSCAN<GridIndexerType>(ffcl::DBSCAN<GridIndexerType>::Options().min_samples(1));
    EXPECT_NO_THROW(defaulted.predict(grid));
}

// TreeDBSCAN runs over any radius index, a grid included. A grid answers only the radius its cells were
// sized for: the samples of the query's own cell come back without a distance test, and only the cells
// within the grid's radius are visited. A TreeDBSCAN radius that differed from the grid's, or an unset one
// (the 0.1 default), silently gave wrong labels. A different radius is rejected and an unset one adopts the
// grid's, as GridDBSCAN does; from the samples, the grid is built with the DBSCAN radius.
TEST(DBSCANTest, TreeStrategyOverAGridUsesTheGridRadius) {
    using GridIndexerType = ffcl::datastruct::grid::GridIndexer<std::vector<float>::iterator>;
    using TreeDBSCANType  = ffcl::dbscan::TreeDBSCAN<GridIndexerType>;
    using OptionsType     = TreeDBSCANType::Options;

    for (const std::size_t n_features : {1u, 2u, 3u}) {
        auto data = Oracle::lattice_samples<float>(300, n_features, static_cast<std::uint32_t>(990 + n_features), 16);
        const auto radius   = lattice_radius<float>(0.02 * static_cast<double>(n_features));
        const auto expected = Oracle::dbscan(data, n_features, static_cast<double>(radius), 3);

        const auto grid =
            GridIndexerType(data.begin(), data.end(), n_features, GridIndexerType::Options().radius(radius));

        const auto adopted = labels_with_one_and_four_threads(
            [&] { return TreeDBSCANType(OptionsType().min_samples(3)).predict(grid); });
        EXPECT_EQ(adopted, expected) << "unset radius, features " << n_features;

        EXPECT_EQ(TreeDBSCANType(OptionsType().radius(radius).min_samples(3)).predict(grid), expected)
            << "same radius, features " << n_features;

        EXPECT_THROW(TreeDBSCANType(OptionsType().radius(2.0F * radius).min_samples(3)).predict(grid),
                     std::invalid_argument)
            << "features " << n_features;
        EXPECT_THROW(TreeDBSCANType(OptionsType().radius(0.5F * radius).min_samples(3)).predict(grid),
                     std::invalid_argument)
            << "features " << n_features;

        EXPECT_EQ(
            TreeDBSCANType(OptionsType().radius(radius).min_samples(3)).predict(data.begin(), data.end(), n_features),
            expected)
            << "from the samples, features " << n_features;
    }
}

// The grid stores the row and the last-axis coordinate of a cell in 32 bits. A last axis of more than 2^32
// cells wrapped those coordinates, and the adjacency, which sweeps the cells of a row in last-axis order,
// then missed the neighbours on either side of the wrap: two samples half a radius apart were noise. Such a
// grid is not built, so the runtime dispatcher and the tree indexer's grid shortcut take the tree.
TEST(DBSCANTest, ALastAxisOfMoreThan2Pow32CellsFallsBackToTheTree) {
    using GridIndexerType = ffcl::datastruct::grid::GridIndexer<std::vector<double>::iterator>;

    for (const std::size_t n_features : {1u, 2u}) {
        // radius 1: the cell width is 0.9 / sqrt(n_features) and the reach two cells, so the padded
        // last-axis coordinate of x is floor(x / width) + 2, which reaches 2^32 at x = (2^32 - 2) * width
        const auto cell_width = 0.9 / std::sqrt(static_cast<double>(n_features));
        const auto wrap       = (4294967296.0 - 2.0) * cell_width;

        auto data                = std::vector<double>(3 * n_features, 0.0);
        data[2 * n_features - 1] = wrap - 0.3;
        data[3 * n_features - 1] = wrap + 0.2;

        const auto expected = Oracle::dbscan(data, n_features, 1.0, 1);
        ASSERT_EQ(expected, (std::vector<std::size_t>{0, 1, 1}));

        EXPECT_THROW(GridIndexerType(data.begin(), data.end(), n_features, GridIndexerType::Options().radius(1.0)),
                     std::invalid_argument)
            << "features " << n_features;

        const auto dbscan = ffcl::DBSCAN<>(ffcl::DBSCAN<>::Options<double>().radius(1.0).min_samples(1));
        EXPECT_EQ(dbscan.predict(data.begin(), data.end(), n_features), expected) << "features " << n_features;

        EXPECT_EQ(dbscan_from_samples(data, n_features, 1.0, 1), expected) << "features " << n_features;
        EXPECT_EQ(dbscan_from_tree(data,
                                   n_features,
                                   1.0,
                                   1,
                                   Oracle::tree_options<double>(Oracle::AxisPolicy::highest_variance,
                                                                Oracle::SplitPolicy::quickselect_median,
                                                                16)),
                  expected)
            << "features " << n_features;
    }
}

// A grid-typed DBSCAN over integral features cannot build its grid (see
// GridIndexerTest.RefusesIntegralFeatures): it throws instead of labelling (0,0) and (3,3) as one cluster
// at radius 5, while the runtime dispatcher takes the tree and gets the Manhattan answer.
TEST(DBSCANTest, AGridOverIntegralFeaturesIsRefused) {
    using IntGridIndexerType = ffcl::datastruct::grid::GridIndexer<std::vector<int>::iterator>;

    auto data = std::vector<int>{0, 0, 3, 3, 0, 1};

    const auto options = ffcl::dbscan::Options<int>().radius(5).min_samples(1);

    EXPECT_THROW((void)ffcl::DBSCAN<IntGridIndexerType>(options).predict(data.begin(), data.end(), 2),
                 std::invalid_argument);
    EXPECT_EQ(ffcl::DBSCAN<>(options).predict(data.begin(), data.end(), 2), (std::vector<std::size_t>{1, 0, 1}));
}

// The runtime dispatcher keeps the integral default radius of 1, under which duplicates are neighbours.
TEST(DBSCANTest, RuntimeDispatchKeepsTheIntegralDefaultRadius) {
    auto data = std::vector<std::int32_t>{3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 4, 3};

    const auto dbscan = ffcl::DBSCAN<>();
    EXPECT_EQ(dbscan.predict(data.begin(), data.end(), 2), (std::vector<std::size_t>{1, 1, 1, 1, 1, 1, 0}));
}

// `max_features` and `min_parallel_samples` only choose how the labels are computed (grid or tree, the
// sequential frontier or the parallel phases), never which labels come out: every combination gives the
// oracle's labels, through the runtime dispatcher, the tree-typed samples-first entry point and a grid
// index, in float and double.
template <typename T>
void expect_strategy_options_never_change_the_labels() {
    using TreeType        = Oracle::TreeType<T>;
    using GridIndexerType = ffcl::datastruct::grid::GridIndexer<typename std::vector<T>::iterator>;

    for (const std::size_t n_features : {1u, 2u, 3u, 4u}) {
        auto       data = Oracle::lattice_samples<T>(300, n_features, static_cast<std::uint32_t>(900 + n_features), 16);
        const auto radius = lattice_radius<T>(0.02 * static_cast<double>(n_features));

        const auto expected = Oracle::dbscan(data, n_features, static_cast<double>(radius), 3);

        for (const std::size_t max_features : {0u, 1u, 3u, 8u}) {
            for (const auto min_parallel_samples : {std::size_t{0}, std::size_t{1}, std::size_t{1} << 30}) {
                const auto context = std::string{"features "} + std::to_string(n_features) + ", max_features " +
                                     std::to_string(max_features) + ", min_parallel_samples " +
                                     std::to_string(min_parallel_samples);

                const auto options = ffcl::dbscan::Options<T>()
                                         .radius(radius)
                                         .min_samples(3)
                                         .max_features(max_features)
                                         .min_parallel_samples(min_parallel_samples);

                EXPECT_EQ(ffcl::DBSCAN<>(options).predict(data.begin(), data.end(), n_features), expected)
                    << "DBSCAN<>, " << context;
                EXPECT_EQ(ffcl::DBSCAN<TreeType>(options).predict(data.begin(), data.end(), n_features), expected)
                    << "DBSCAN<KDTree>, " << context;

                if (n_features <= max_features) {
                    const auto grid = GridIndexerType(data.begin(),
                                                      data.end(),
                                                      n_features,
                                                      typename GridIndexerType::Options()
                                                          .radius(radius)
                                                          .max_features(max_features)
                                                          .min_parallel_samples(min_parallel_samples));
                    EXPECT_EQ(ffcl::DBSCAN<GridIndexerType>(options).predict(grid), expected)
                        << "DBSCAN<GridIndexer>, " << context;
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

// No neighbourhood holds more than the largest `min_samples`, so every sample is noise. The parallel tree
// phases used to count against `min_samples + 1`, which wraps to 0 there and made every sample core.
TEST(DBSCANTest, TheLargestMinSamplesMakesEverySampleNoise) {
    auto       data        = gapped_grid_4d(/*n_side=*/3);
    const auto n_features  = std::size_t{4};
    const auto min_samples = std::numeric_limits<std::size_t>::max();
    const auto noise       = std::vector<std::size_t>(data.size() / n_features, 0);

#if defined(_OPENMP) && defined(THREADS_ENABLED) && THREADS_ENABLED
    const auto previous_threads = omp_get_max_threads();
    omp_set_num_threads(1);
#endif
    const auto frontier_labels = Fixture::run_dbscan(data, n_features, 1.05F, min_samples);
#if defined(_OPENMP) && defined(THREADS_ENABLED) && THREADS_ENABLED
    omp_set_num_threads(4);
#endif
    const auto phase_labels = Fixture::run_dbscan(data, n_features, 1.05F, min_samples);
    const auto dispatcher_labels =
        ffcl::DBSCAN<>(ffcl::DBSCAN<>::Options<dType>().radius(1.05F).min_samples(min_samples))
            .predict(data.begin(), data.end(), n_features);
    const auto grid_labels = ffcl::DBSCAN<>(ffcl::DBSCAN<>::Options<dType>().radius(1.05F).min_samples(min_samples))
                                 .predict(data.begin(), data.end(), 2);
#if defined(_OPENMP) && defined(THREADS_ENABLED) && THREADS_ENABLED
    omp_set_num_threads(previous_threads);
#endif
    EXPECT_EQ(frontier_labels, noise);
    EXPECT_EQ(phase_labels, noise);
    EXPECT_EQ(dispatcher_labels, noise);
    EXPECT_EQ(grid_labels, std::vector<std::size_t>(data.size() / 2, 0));
}

// `DBSCAN<>` keeps the radius as a double and converts it to the samples' feature type. A radius above
// float's range does not convert (undefined behaviour), and a positive one below float's smallest value
// rounds to zero, so duplicate samples stop being neighbours. Both must behave as the radius says:
// everything is a neighbour of everything, or only the duplicates are. (Float distances are squared in
// float, so the samples stay close enough for their squares to be finite.)
TEST(DBSCANTest, ARadiusOutsideTheFeatureRangeKeepsItsMeaning) {
    auto data = std::vector<float>{0.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 3.0f, 4.0f, 1.0e18f, -1.0e18f};

    for (const std::size_t n_features : {1u, 2u}) {
        for (const auto radius : {1.0e300, std::numeric_limits<double>::max(), 1.0e-60}) {
            for (const std::size_t min_samples : {0u, 1u}) {
                const auto expected = Oracle::dbscan(data, n_features, radius, min_samples);
                for (const std::size_t max_features : {0u, 3u}) {
                    const auto dbscan = ffcl::DBSCAN<>(ffcl::DBSCAN<>::Options<double>()
                                                           .radius(radius)
                                                           .min_samples(min_samples)
                                                           .max_features(max_features));
                    EXPECT_EQ(dbscan.predict(data.begin(), data.end(), n_features), expected)
                        << n_features << " features, radius " << radius << ", min_samples " << min_samples
                        << ", max_features " << max_features;
                }
            }
        }
    }
    // the radii really are outside float's range: everything is one cluster, or only the duplicates are
    EXPECT_EQ(Oracle::dbscan(data, 2, 1.0e300, 1), (std::vector<std::size_t>{1, 1, 1, 1, 1}));
    EXPECT_EQ(Oracle::dbscan(data, 2, 1.0e-60, 1), (std::vector<std::size_t>{1, 1, 0, 0, 0}));

    // An integral distance is an integer: a radius of 0.5 keeps exactly the duplicates as neighbours (it used to
    // truncate to 0, which keeps none), and a radius above the type's range keeps everything.
    auto integers = std::vector<int>{0, 0, 0, 0, 3, 4};
    for (const auto& [radius, expected] : {std::make_pair(0.5, std::vector<std::size_t>{1, 1, 0}),
                                           std::make_pair(1.0e300, std::vector<std::size_t>{1, 1, 1})}) {
        const auto dbscan = ffcl::DBSCAN<>(ffcl::DBSCAN<>::Options<double>().radius(radius).min_samples(1));
        EXPECT_EQ(dbscan.predict(integers.begin(), integers.end(), 2), expected) << "integral, radius " << radius;
    }
}

// `max_features` lets a caller send more than three features to the grid, which then must still measure
// every feature. The cell neighbourhood the grid enumerates has (2 reach + 1)^d offsets, 43 million at
// eight features, so from eight features on the grid is refused and the dispatcher takes the tree.
TEST(DBSCANTest, AMaxFeaturesAboveThreeStillMeasuresEveryFeature) {
    using GridIndexerType = ffcl::datastruct::grid::GridIndexer<std::vector<double>::iterator>;
    using GridType        = typename GridIndexerType::GridType;

    for (const std::size_t n_features : {4u, 5u, 7u, 8u}) {
        auto data = Oracle::lattice_samples<double>(300, n_features, static_cast<std::uint32_t>(90 + n_features), 16);

        auto most_clusters = std::size_t{0};
        for (const auto relative_squared_radius : {0.01, 0.02, 0.04}) {
            const auto radius      = lattice_radius<double>(relative_squared_radius * static_cast<double>(n_features));
            const auto expected    = Oracle::dbscan(data, n_features, radius, 2);
            const auto context     = std::to_string(n_features) + " features, radius " + std::to_string(radius);
            most_clusters          = std::max(most_clusters, *std::max_element(expected.begin(), expected.end()));
            const auto min_samples = std::size_t{2};

            const auto dispatcher = ffcl::DBSCAN<>(
                ffcl::DBSCAN<>::Options<double>().radius(radius).min_samples(min_samples).max_features(n_features));
            EXPECT_EQ(dispatcher.predict(data.begin(), data.end(), n_features), expected) << "DBSCAN<>, " << context;

            auto       grid  = GridType{};
            const bool built = grid.build(data.begin(),
                                          data.end(),
                                          n_features,
                                          typename GridType::Options().radius(radius).max_features(n_features));
            EXPECT_EQ(built, n_features <= 7) << context;
            if (built) {
                const auto indexer =
                    GridIndexerType(data.begin(),
                                    data.end(),
                                    n_features,
                                    typename GridIndexerType::Options().radius(radius).max_features(n_features));
                EXPECT_EQ(ffcl::DBSCAN<GridIndexerType>(
                              ffcl::dbscan::Options<double>().radius(radius).min_samples(min_samples))
                              .predict(indexer),
                          expected)
                    << "DBSCAN<GridIndexer>, " << context;
            }
        }
        // several clusters, so that a distance measured on some features only cannot give the same labels
        EXPECT_GT(most_clusters, std::size_t{2}) << n_features << " features";
    }
}

// The tree phases only run in parallel from 1024 samples on (`TreeDBSCAN::kMinParallelSamples`), so the
// 256-sample four-dimensional test above runs them on one thread even with four threads available. This
// one clusters 1296 samples, so every phase really runs on several threads and ThreadSanitizer sees the
// accesses of phase 3, where a core sample once rewrote its own root's label while other threads read it.
TEST(DBSCANTest, TreePhasesRunInParallelAboveTheThreshold) {
    auto       data       = gapped_grid_4d(/*n_side=*/6);
    const auto n_features = std::size_t{4};
    const auto radius     = 1.05F;
    ASSERT_GE(data.size() / n_features, std::size_t{1024});

    for (const auto min_samples : {std::size_t{2}, std::size_t{7}}) {
        const auto expected = reference_dbscan(data, n_features, radius, min_samples);

#if defined(_OPENMP) && defined(THREADS_ENABLED) && THREADS_ENABLED
        const auto previous_threads = omp_get_max_threads();
        omp_set_num_threads(4);
#endif
        const auto phase_labels = Fixture::run_dbscan(data, n_features, radius, min_samples);
#if defined(_OPENMP) && defined(THREADS_ENABLED) && THREADS_ENABLED
        omp_set_num_threads(previous_threads);
#endif
        EXPECT_EQ(phase_labels, expected) << "min_samples " << min_samples;
    }
}

}  // namespace
