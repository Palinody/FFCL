// The WithMemory buffer: the same admission as Unsorted, but a candidate whose index is already in the
// visited set is ignored. The visited set belongs to the caller and is only read here.

#include <gtest/gtest.h>

#include "ffcl/search/buffer/WithMemory.hpp"

#include <algorithm>
#include <cstddef>
#include <unordered_set>
#include <vector>

namespace {

using dType = float;

using DistancesIt    = std::vector<dType>::iterator;
using VisitedIndices = std::unordered_set<std::size_t>;
using MemoryBuffer   = ffcl::search::buffer::
    WithMemory<DistancesIt, ffcl::datastruct::bounds::UnboundedBallView<DistancesIt>, VisitedIndices>;

auto make_query() -> std::vector<dType> {
    return {0.0F, 0.0F};
}

TEST(WithMemoryTest, VisitedCandidatesAreIgnored) {
    auto query   = make_query();
    auto visited = VisitedIndices{1};

    auto buffer = MemoryBuffer(query.begin(), query.end(), visited, std::size_t{4});

    buffer.update(0, 4.0F);
    buffer.update(1, 1.0F);  // visited: ignored although it is the closest
    buffer.update(2, 9.0F);

    auto indices = buffer.indices();
    std::sort(indices.begin(), indices.end());
    EXPECT_EQ(indices, (std::vector<std::size_t>{0, 2}));
    EXPECT_EQ(buffer.closest_index(), 0u);
}

TEST(WithMemoryTest, AVisitedSetFilledLaterIsObserved) {
    auto query   = make_query();
    auto visited = VisitedIndices{};
    auto buffer  = MemoryBuffer(query.begin(), query.end(), visited, std::size_t{4});

    buffer.update(0, 4.0F);
    EXPECT_EQ(buffer.size(), 1u);

    visited.insert(1);
    buffer.update(1, 1.0F);
    EXPECT_EQ(buffer.size(), 1u);

    visited.clear();
    buffer.update(1, 1.0F);
    EXPECT_EQ(buffer.size(), 2u);
}

TEST(WithMemoryTest, CapacityStillPrunesTheUnvisitedCandidates) {
    auto query   = make_query();
    auto visited = VisitedIndices{};
    auto buffer  = MemoryBuffer(query.begin(), query.end(), visited, std::size_t{2});

    buffer.update(0, 25.0F);
    buffer.update(1, 9.0F);
    buffer.update(2, 16.0F);
    buffer.update(3, 4.0F);

    auto indices = buffer.indices();
    std::sort(indices.begin(), indices.end());
    EXPECT_EQ(indices, (std::vector<std::size_t>{1, 3}));
    EXPECT_EQ(buffer.closest_index(), 3u);
    EXPECT_FLOAT_EQ(buffer.closest_distance(), 2.0F);
}

TEST(WithMemoryTest, AMovedVisitedSetIsOwnedByTheBuffer) {
    auto query   = make_query();
    auto visited = VisitedIndices{2};

    auto buffer = MemoryBuffer(query.begin(), query.end(), std::move(visited), std::size_t{4});

    buffer.update(2, 1.0F);
    buffer.update(3, 4.0F);

    auto indices = buffer.indices();
    std::sort(indices.begin(), indices.end());
    EXPECT_EQ(indices, (std::vector<std::size_t>{3}));
}

TEST(WithMemoryTest, CapacityZeroKeepsNothing) {
    auto query   = make_query();
    auto visited = VisitedIndices{};
    auto buffer  = MemoryBuffer(query.begin(), query.end(), visited, std::size_t{0});

    buffer.update(0, 1.0F);

    EXPECT_TRUE(buffer.empty());
}

}  // namespace
