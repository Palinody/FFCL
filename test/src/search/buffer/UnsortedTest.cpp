// The Unsorted buffer on its own: capacity, admission, pruning, iteration and the closest/furthest
// bookkeeping. The SingleTreeTraverser oracle tests cover the same buffer through a tree; these pin the buffer's own
// contract.

#include <gtest/gtest.h>

#include "ffcl/search/buffer/Unsorted.hpp"

#include <algorithm>
#include <cstddef>
#include <vector>

namespace {

using dType = float;

using QueryIterator  = std::vector<dType>::iterator;
using DistancesIt    = std::vector<dType>::iterator;
using UnsortedBuffer = ffcl::search::buffer::Unsorted<DistancesIt>;

auto make_query() -> std::vector<dType> {
    return {0.0F, 0.0F};
}

auto make_buffer(std::vector<dType>& query, std::size_t capacity) -> UnsortedBuffer {
    return UnsortedBuffer(query.begin(), query.end(), capacity);
}

TEST(UnsortedTest, CapacityIsReportedAndNeverExceeded) {
    auto query  = make_query();
    auto buffer = make_buffer(query, 3);

    EXPECT_EQ(buffer.max_capacity(), 3u);
    EXPECT_EQ(buffer.remaining_capacity(), 3u);
    EXPECT_TRUE(buffer.empty());

    buffer.update(0, 25.0F);
    buffer.update(1, 9.0F);
    buffer.update(2, 16.0F);

    EXPECT_EQ(buffer.size(), 3u);
    EXPECT_EQ(buffer.remaining_capacity(), 0u);
    EXPECT_FALSE(buffer.empty());
}

TEST(UnsortedTest, KeepsTheSmallestSquaredDistancesAndPrunesTheRest) {
    auto query  = make_query();
    auto buffer = make_buffer(query, 3);

    buffer.update(0, 25.0F);  // distance 5
    buffer.update(1, 9.0F);   // distance 3
    buffer.update(2, 16.0F);  // distance 4
    buffer.update(3, 4.0F);   // distance 2, replaces index 0

    auto indices = buffer.indices();
    std::sort(indices.begin(), indices.end());
    EXPECT_EQ(indices, (std::vector<std::size_t>{1, 2, 3}));

    EXPECT_EQ(buffer.closest_index(), 3u);
    EXPECT_FLOAT_EQ(buffer.closest_distance(), 2.0F);
    EXPECT_EQ(buffer.furthest_index(), 2u);
    EXPECT_FLOAT_EQ(buffer.furthest_distance(), 4.0F);

    // a worse candidate is rejected without changing anything
    buffer.update(4, 36.0F);
    EXPECT_EQ(buffer.size(), 3u);
    const auto kept = buffer.indices();
    EXPECT_EQ(std::find(kept.begin(), kept.end(), 4u), kept.end());
}

TEST(UnsortedTest, CapacityZeroKeepsNothing) {
    auto query  = make_query();
    auto buffer = make_buffer(query, 0);

    buffer.update(0, 1.0F);
    buffer.update(1, 0.0F);

    EXPECT_TRUE(buffer.empty());
    EXPECT_EQ(buffer.size(), 0u);
    EXPECT_EQ(buffer.remaining_capacity(), 0u);
}

TEST(UnsortedTest, TheDefaultCapacityIsUnbounded) {
    auto query  = make_query();
    auto buffer = UnsortedBuffer(query.begin(), query.end());

    for (std::size_t index = 0; index < 40; ++index) {
        buffer.update(index, static_cast<dType>(index));
    }
    EXPECT_EQ(buffer.size(), 40u);
}

TEST(UnsortedTest, DistancesAreEuclideanWhateverTheRankingIs) {
    auto query  = make_query();
    auto buffer = make_buffer(query, 2);

    buffer.update(7, 9.0F);
    buffer.update(8, 16.0F);

    const auto distances = buffer.distances();
    ASSERT_EQ(distances.size(), 2u);
    EXPECT_FLOAT_EQ(distances[0], 3.0F);
    EXPECT_FLOAT_EQ(distances[1], 4.0F);
}

TEST(UnsortedTest, IndicesAreIterableInInsertionOrder) {
    auto query  = make_query();
    auto buffer = make_buffer(query, 4);

    for (std::size_t index = 0; index < 4; ++index) {
        buffer.update(index, static_cast<dType>(index));
    }

    auto seen = std::vector<std::size_t>{};
    for (const auto index : buffer.indices()) {
        seen.push_back(index);
    }
    EXPECT_EQ(seen, (std::vector<std::size_t>{0, 1, 2, 3}));
}

TEST(UnsortedTest, AReplacementUpdatesTheFurthestCandidate) {
    auto query  = make_query();
    auto buffer = make_buffer(query, 2);

    buffer.update(0, 100.0F);
    buffer.update(1, 81.0F);
    EXPECT_EQ(buffer.furthest_index(), 0u);

    buffer.update(2, 64.0F);
    EXPECT_EQ(buffer.size(), 2u);
    EXPECT_EQ(buffer.furthest_index(), 1u);
    EXPECT_FLOAT_EQ(buffer.furthest_distance(), 9.0F);
}

}  // namespace
