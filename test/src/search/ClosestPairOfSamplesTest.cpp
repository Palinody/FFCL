#include <gtest/gtest.h>

#include "ffcl/common/Views.hpp"
#include "ffcl/search/ClosestPairOfSamples.hpp"

#include <span>
#include <vector>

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

    const auto samples = ffcl::make_samples_view(data, n_features);

    const auto edge =
        ffcl::search::algorithms::simple_dual_set_shortest_edge(std::span<const std::size_t>(query_indices),
                                                                samples,
                                                                std::span<const std::size_t>(reference_indices),
                                                                samples);

    EXPECT_LT(std::get<0>(edge), 4u) << "the query endpoint must come from the first square";
    EXPECT_GE(std::get<1>(edge), 4u) << "the reference endpoint must come from the second square";
    EXPECT_NEAR(std::get<2>(edge), kClosestCrossSquareDistance, 1e-4);
}

// A compile-time feature count (and sample count) finds the same edge, bit for bit.
TEST(ClosestPairOfSamplesTest, StaticExtentsFindTheSameEdge) {
    auto& data = Fixture::two_blobs();

    auto query_indices     = Fixture::make_indices(4);
    auto reference_indices = std::vector<std::size_t>{4, 5, 6, 7};

    const auto query_span     = std::span<const std::size_t>(query_indices);
    const auto reference_span = std::span<const std::size_t>(reference_indices);

    const auto dynamic_samples = ffcl::make_samples_view(data, 2);
    const auto static_samples  = ffcl::make_samples_view<2>(data);
    const auto fixed_samples   = ffcl::make_samples_view<8, 2>(data);

    const auto dynamic_edge = ffcl::search::algorithms::simple_dual_set_shortest_edge(query_span,
                                                                                      dynamic_samples,
                                                                                      reference_span,
                                                                                      dynamic_samples);
    const auto static_edge  = ffcl::search::algorithms::simple_dual_set_shortest_edge(query_span,
                                                                                      static_samples,
                                                                                      reference_span,
                                                                                      static_samples);
    const auto fixed_edge   = ffcl::search::algorithms::simple_dual_set_shortest_edge(query_span,
                                                                                      fixed_samples,
                                                                                      reference_span,
                                                                                      fixed_samples);

    EXPECT_EQ(dynamic_edge, static_edge);
    EXPECT_EQ(dynamic_edge, fixed_edge);
}

// Two distinct samples at the same position are the shortest edge, at distance zero. Only a sample paired with
// itself is skipped.
TEST(ClosestPairOfSamplesTest, DuplicateSamplesAreTheShortestEdgeAtDistanceZero) {
    using ffcl::search::algorithms::simple_dual_set_shortest_edge;

    auto       data    = std::vector<dType>{0.0F, 0.0F, 5.0F};
    const auto samples = ffcl::make_samples_view(data, 1);

    auto       query_indices     = std::vector<std::size_t>{0};
    auto       reference_indices = std::vector<std::size_t>{1, 2};
    const auto edge              = simple_dual_set_shortest_edge(std::span<const std::size_t>(query_indices),
                                                                 samples,
                                                                 std::span<const std::size_t>(reference_indices),
                                                                 samples);
    EXPECT_EQ(std::get<0>(edge), 0u);
    EXPECT_EQ(std::get<1>(edge), 1u);
    EXPECT_EQ(std::get<2>(edge), 0.0F);

    // one set: a sample is never paired with itself, but its duplicate is
    auto       other_data    = std::vector<dType>{0.0F, 3.0F, 3.0F};
    const auto other_samples = ffcl::make_samples_view(other_data, 1);
    auto       all_indices   = std::vector<std::size_t>{0, 1, 2};
    const auto all           = std::span<const std::size_t>(all_indices);
    const auto self_edge     = simple_dual_set_shortest_edge(all, other_samples, all, other_samples);
    EXPECT_EQ(std::get<0>(self_edge), 1u);
    EXPECT_EQ(std::get<1>(self_edge), 2u);
    EXPECT_EQ(std::get<2>(self_edge), 0.0F);
}

}  // namespace
