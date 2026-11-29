#include <gtest/gtest.h>

#include "ffcl/common/algorithms/NthNearest.hpp"

#include <algorithm>
#include <cstddef>
#include <numeric>
#include <utility>
#include <vector>

namespace {

using ffcl::common::algorithms::nth_nearest_reference;

// The oracle: sort every (distance, position) pair stably and take the requested rank. A stable sort
// keeps equal distances in position order, which is the tie rule.
auto oracle(const std::vector<double>& distances, std::size_t rank) -> std::pair<std::size_t, double> {
    auto order = std::vector<std::pair<double, std::size_t>>{};
    order.reserve(distances.size());
    for (std::size_t position = 0; position < distances.size(); ++position) {
        order.emplace_back(distances[position], position);
    }
    std::stable_sort(order.begin(), order.end());
    return {order[rank - 1].second, order[rank - 1].first};
}

TEST(NthNearestTest, MatchesTheOracleForEveryRank) {
    const auto distances = std::vector<double>{5.0, 1.0, 4.0, 1.5, 3.0, 0.5, 2.0};

    const auto distance_of = [&distances](std::size_t position) { return distances[position]; };

    for (std::size_t rank = 1; rank <= distances.size(); ++rank) {
        const auto expected = oracle(distances, rank);
        const auto actual   = nth_nearest_reference(rank, distances.size(), distance_of);

        EXPECT_EQ(actual.index, expected.first) << "rank " << rank;
        EXPECT_DOUBLE_EQ(actual.distance, expected.second) << "rank " << rank;
    }
}

// Ties take consecutive ranks in position order. The old rule skipped a reference at the same distance as
// a closer one, so "second nearest" meant "second distinct distance".
TEST(NthNearestTest, TiesTakeConsecutiveRanksInPositionOrder) {
    // positions 0, 1 and 2 are all at distance 1.0
    const auto distances = std::vector<double>{1.0, 1.0, 1.0, 2.0};

    const auto distance_of = [&distances](std::size_t position) { return distances[position]; };

    const auto nearest = nth_nearest_reference<1>(distances.size(), distance_of);
    EXPECT_EQ(nearest.index, 0u);
    EXPECT_DOUBLE_EQ(nearest.distance, 1.0);

    const auto second = nth_nearest_reference<2>(distances.size(), distance_of);
    EXPECT_EQ(second.index, 1u) << "the second nearest is the second of the tied references";
    EXPECT_DOUBLE_EQ(second.distance, 1.0) << "and its distance equals the nearest one";

    const auto third = nth_nearest_reference<3>(distances.size(), distance_of);
    EXPECT_EQ(third.index, 2u);
    EXPECT_DOUBLE_EQ(third.distance, 1.0);

    const auto fourth = nth_nearest_reference<4>(distances.size(), distance_of);
    EXPECT_EQ(fourth.index, 3u);
    EXPECT_DOUBLE_EQ(fourth.distance, 2.0);
}

// A tie with the current worst does not displace the earlier position.
TEST(NthNearestTest, ATieWithTheWorstKeepsTheEarlierPosition) {
    // the two nearest are 0 and 1; positions 2 and 3 tie at 5.0
    const auto distances = std::vector<double>{1.0, 2.0, 5.0, 5.0};

    const auto distance_of = [&distances](std::size_t position) { return distances[position]; };

    EXPECT_EQ(nth_nearest_reference<2>(distances.size(), distance_of).index, 1u);
    EXPECT_EQ(nth_nearest_reference<3>(distances.size(), distance_of).index, 2u);
    EXPECT_EQ(nth_nearest_reference<4>(distances.size(), distance_of).index, 3u);
}

// The run-time bridge has to agree with the compile-time forms for the ranks it dispatches on.
TEST(NthNearestTest, RuntimeBridgeAgreesWithTheCompileTimeForms) {
    const auto distances = std::vector<double>{4.0, 1.0, 3.0, 1.0, 2.0};

    const auto distance_of = [&distances](std::size_t position) { return distances[position]; };

    for (std::size_t rank = 1; rank <= distances.size(); ++rank) {
        const auto expected = oracle(distances, rank);
        const auto actual   = nth_nearest_reference(rank, distances.size(), distance_of);

        EXPECT_EQ(actual.index, expected.first) << "rank " << rank;
        EXPECT_DOUBLE_EQ(actual.distance, expected.second) << "rank " << rank;
    }
}

// The ranking keeps the N best of a long scan without allocating, so a large input has to give the same
// answer as the oracle.
TEST(NthNearestTest, RanksALargeInput) {
    auto        distances = std::vector<double>(1000);
    std::size_t state     = 12345;
    for (auto& distance : distances) {
        state    = state * 1103515245 + 12345;
        distance = static_cast<double>((state / 65536) % 1000) / 100.0;
    }

    const auto distance_of = [&distances](std::size_t position) { return distances[position]; };

    for (const auto rank : {std::size_t{1}, std::size_t{2}, std::size_t{3}}) {
        const auto expected = oracle(distances, rank);
        const auto actual   = nth_nearest_reference(rank, distances.size(), distance_of);

        EXPECT_EQ(actual.index, expected.first) << "rank " << rank;
        EXPECT_DOUBLE_EQ(actual.distance, expected.second) << "rank " << rank;
    }
}

}  // namespace
