#include <gtest/gtest.h>

#include "ffcl/search/ClosestPairOfSamples.hpp"

#include "base_fixtures/ClusteringFixtures.hpp"

namespace {

using dType = float;

namespace Fixture = ffcl::fixtures;

// The two squares of the fixture are 8 apart. The closest cross-square pair is (.5,.5) -> (9,9) at
// distance sqrt(144.5) = 12.0208, not the corner-to-corner (.5,.5) -> (9.5,9.5) diagonal which is
// longer at 9*sqrt(2) = 12.7279.
constexpr auto kClosestCrossSquareDistance = 12.020815280171307;

// Disjoint query and reference index sets: over a single set the traversal legitimately pairs a
// sample with itself, which is not what these functions are for here.
TEST(ClosestPairOfSamplesTest, BruteForceFindsTheShortestCrossEdge) {
    auto&      data       = Fixture::two_blobs();
    const auto n_features = std::size_t{2};

    auto query_indices     = Fixture::make_indices(4);  // first square
    auto reference_indices = std::vector<std::size_t>{4, 5, 6, 7};

    const auto edge = ffcl::search::algorithms::simple_dual_set_shortest_edge(query_indices.begin(),
                                                                              query_indices.end(),
                                                                              data.begin(),
                                                                              data.end(),
                                                                              n_features,
                                                                              reference_indices.begin(),
                                                                              reference_indices.end(),
                                                                              data.begin(),
                                                                              data.end(),
                                                                              n_features);

    EXPECT_LT(std::get<0>(edge), 4u) << "the query endpoint must come from the first square";
    EXPECT_GE(std::get<1>(edge), 4u) << "the reference endpoint must come from the second square";
    EXPECT_NEAR(std::get<2>(edge), kClosestCrossSquareDistance, 1e-4);
}

// Duplicate samples are a pair at distance zero, not a sample paired with itself: two disjoint sets that
// share a position must return that pair.
TEST(ClosestPairOfSamplesTest, DuplicateSamplesAreAPairAtDistanceZero) {
    const auto data = std::vector<dType>{0, 0, 5};

    const auto query_indices     = std::vector<std::size_t>{0};
    const auto reference_indices = std::vector<std::size_t>{1, 2};

    const auto edge = ffcl::search::algorithms::simple_dual_set_shortest_edge(query_indices.begin(),
                                                                              query_indices.end(),
                                                                              data.begin(),
                                                                              data.end(),
                                                                              std::size_t{1},
                                                                              reference_indices.begin(),
                                                                              reference_indices.end(),
                                                                              data.begin(),
                                                                              data.end(),
                                                                              std::size_t{1});

    EXPECT_EQ(std::get<0>(edge), 0u);
    EXPECT_EQ(std::get<1>(edge), 1u);
    EXPECT_EQ(std::get<2>(edge), dType{0});
}

// Over one set, a sample is never paired with itself, but its duplicate is.
TEST(ClosestPairOfSamplesTest, OverOneSetASampleIsPairedWithItsDuplicateNotWithItself) {
    const auto data    = std::vector<dType>{0, 3, 3};
    const auto indices = std::vector<std::size_t>{0, 1, 2};

    const auto edge = ffcl::search::algorithms::simple_dual_set_shortest_edge(indices.begin(),
                                                                              indices.end(),
                                                                              data.begin(),
                                                                              data.end(),
                                                                              std::size_t{1},
                                                                              indices.begin(),
                                                                              indices.end(),
                                                                              data.begin(),
                                                                              data.end(),
                                                                              std::size_t{1});

    EXPECT_EQ(std::get<0>(edge), 1u);
    EXPECT_EQ(std::get<1>(edge), 2u);
    EXPECT_EQ(std::get<2>(edge), dType{0});

    const auto pair = std::vector<std::size_t>{0, 1};

    const auto pair_edge = ffcl::search::algorithms::simple_dual_set_shortest_edge(pair.begin(),
                                                                                   pair.end(),
                                                                                   data.begin(),
                                                                                   data.end(),
                                                                                   std::size_t{1},
                                                                                   pair.begin(),
                                                                                   pair.end(),
                                                                                   data.begin(),
                                                                                   data.end(),
                                                                                   std::size_t{1});

    EXPECT_EQ(std::get<0>(pair_edge), 0u);
    EXPECT_EQ(std::get<1>(pair_edge), 1u);
    EXPECT_EQ(std::get<2>(pair_edge), dType{3});
}

}  // namespace
