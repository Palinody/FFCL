// The WithUnionFind buffer: it only offers candidates from another component than the query's, and ranks
// them by the mutual reachability distance when core distances are supplied.

#include <gtest/gtest.h>

#include "ffcl/datastruct/UnionFind.hpp"
#include "ffcl/datastruct/bounds/AABBSegmentsView.hpp"
#include "ffcl/datastruct/bounds/segment/LowerBoundAndUpperBound.hpp"
#include "ffcl/search/buffer/WithUnionFind.hpp"

#include <algorithm>
#include <cstddef>
#include <vector>

namespace {

using dType = float;

using DistancesIt = std::vector<dType>::iterator;
using UnionFind   = ffcl::datastruct::UnionFind<std::size_t>;
using UnionBuffer = ffcl::search::buffer::WithUnionFind<DistancesIt>;

auto make_query() -> std::vector<dType> {
    return {0.0F, 0.0F};
}

TEST(WithUnionFindTest, CandidatesInTheQueryComponentAreRejected) {
    auto query      = make_query();
    auto union_find = UnionFind(5);
    union_find.merge(0, 1);
    union_find.merge(0, 2);

    auto buffer = UnionBuffer(query.begin(), query.end(), union_find, std::size_t{0}, std::size_t{4});

    buffer.update(1, 1.0F);  // same component
    buffer.update(2, 1.0F);  // same component
    buffer.update(3, 4.0F);  // other component
    buffer.update(4, 9.0F);  // other component

    auto indices = buffer.indices();
    std::sort(indices.begin(), indices.end());
    EXPECT_EQ(indices, (std::vector<std::size_t>{3, 4}));
}

TEST(WithUnionFindTest, MergingTheComponentsPrunesTheOldCandidate) {
    auto query      = make_query();
    auto union_find = UnionFind(3);

    auto buffer = UnionBuffer(query.begin(), query.end(), union_find, std::size_t{0}, std::size_t{4});

    buffer.update(1, 4.0F);
    EXPECT_EQ(buffer.size(), 1u);

    union_find.merge(0, 1);
    buffer.update(1, 4.0F);

    EXPECT_EQ(buffer.size(), 1u) << "the second offer is in the query's component now";
}

TEST(WithUnionFindTest, CoreDistancesTurnTheRankingIntoTheMutualReachabilityDistance) {
    auto query      = make_query();
    auto union_find = UnionFind(3);

    auto buffer = UnionBuffer(query.begin(), query.end(), union_find, std::size_t{0}, std::size_t{4});

    auto core_distances = std::vector<dType>{1.0F, 5.0F, 2.0F};
    buffer.set_core_distances(core_distances.data(), std::size_t{0});

    // squared distance 4 -> Euclidean 2, mutual reachability max(2, core[0]=1, core[1]=5) = 5
    buffer.update(1, 4.0F);
    // squared distance 9 -> Euclidean 3, mutual reachability max(3, 1, core[2]=2) = 3
    buffer.update(2, 9.0F);

    const auto distances = buffer.distances();
    ASSERT_EQ(distances.size(), 2u);
    EXPECT_FLOAT_EQ(distances[0], 5.0F);
    EXPECT_FLOAT_EQ(distances[1], 3.0F);
    EXPECT_EQ(buffer.closest_index(), 2u);
    EXPECT_FLOAT_EQ(buffer.furthest_distance(), 5.0F);
}

TEST(WithUnionFindTest, SeedingStartsFromAKnownCandidate) {
    auto query      = make_query();
    auto union_find = UnionFind(3);

    auto buffer = UnionBuffer(query.begin(), query.end(), union_find, std::size_t{0}, std::size_t{1});

    buffer.seed(1, 2.0F);
    EXPECT_EQ(buffer.size(), 1u);
    EXPECT_EQ(buffer.closest_index(), 1u);

    // a worse candidate cannot enter the full buffer (squared distance 9 -> Euclidean 3 > 2)
    buffer.update(2, 9.0F);
    EXPECT_EQ(buffer.size(), 1u);
    EXPECT_EQ(buffer.closest_index(), 1u);
}

TEST(WithUnionFindTest, PrecomputedRepresentativesAreUsed) {
    auto query      = make_query();
    auto union_find = UnionFind(4);

    auto buffer = UnionBuffer(query.begin(), query.end(), union_find, std::size_t{0}, std::size_t{4});

    auto representatives = std::vector<std::size_t>{0, 0, 1, 1};
    buffer.set_representatives(representatives.data());

    buffer.update(1, 1.0F);  // representative 0: same component
    buffer.update(2, 4.0F);  // representative 1: other component
    buffer.update(3, 9.0F);  // representative 1: other component

    auto indices = buffer.indices();
    std::sort(indices.begin(), indices.end());
    EXPECT_EQ(indices, (std::vector<std::size_t>{2, 3}));
}

TEST(WithUnionFindTest, TheDistanceFloorIsTheQueryCoreDistance) {
    auto query      = make_query();
    auto union_find = UnionFind(2);

    auto buffer = UnionBuffer(query.begin(), query.end(), union_find, std::size_t{0}, std::size_t{1});

    EXPECT_FLOAT_EQ(buffer.distance_floor(), 0.0F);

    auto core_distances = std::vector<dType>{2.5F, 0.0F};
    buffer.set_core_distances(core_distances.data(), std::size_t{0});
    EXPECT_FLOAT_EQ(buffer.distance_floor(), 2.5F);
}

// A buffer with room left can be improved by any box. Until it is full its furthest ranking is the unreachable
// sentinel, the type's largest value, and over integer features the union-find comparison would square it.
TEST(WithUnionFindTest, ABufferWithRoomLeftCanBeImprovedByAnyBox) {
    using IntegerBuffer = ffcl::search::buffer::WithUnionFind<std::vector<int>::iterator>;
    using SegmentType   = ffcl::datastruct::bounds::segment::LowerBoundAndUpperBound<int>;

    auto query      = std::vector<int>{0, 0};
    auto union_find = UnionFind(3);
    auto buffer     = IntegerBuffer(query.begin(), query.end(), union_find, std::size_t{0}, std::size_t{2});

    const auto segments = std::vector<SegmentType>{SegmentType(1000, 1001), SegmentType(1000, 1001)};
    const auto box      = ffcl::datastruct::bounds::AABBSegmentsView<SegmentType>(segments.data(), 2);

    EXPECT_TRUE(buffer.can_improve(box)) << "an empty buffer";
    buffer.update(1, 4);
    EXPECT_TRUE(buffer.can_improve(box)) << "one candidate, room for two";
    buffer.update(2, 9);
    EXPECT_FALSE(buffer.can_improve(box)) << "a full buffer whose candidates are all closer than the box";
}

}  // namespace
