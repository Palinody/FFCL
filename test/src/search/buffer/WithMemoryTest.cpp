// The WithMemory buffer: the same admission as Unsorted, but a candidate whose index is already in the
// visited set is ignored. The visited set belongs to the caller and is only read here.

#include <gtest/gtest.h>

#include "ffcl/search/Traverser.hpp"
#include "ffcl/search/buffer/WithMemory.hpp"

#include "base_fixtures/ClusteringFixtures.hpp"

#include <algorithm>
#include <cstddef>
#include <set>
#include <type_traits>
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

// A traverser takes the buffer by value and returns it, so an owning buffer is moved on the way in and out. The
// visited set has to move with it: samples 0 and 1 are visited, so the nearest sample to 0 is 2, and the
// returned buffer still reads its own set (the moved-from temporary it came from is gone by then).
TEST(WithMemoryTest, AnOwnedVisitedSetSurvivesATraversal) {
    auto data    = std::vector<dType>{0, 1, 2, 3, 4};
    auto indices = ffcl::fixtures::make_indices(data.size());
    auto tree    = ffcl::fixtures::make_kdtree(data, indices, std::size_t{1}, std::size_t{1});

    const auto traverser = ffcl::search::SingleTreeTraverser<decltype(tree)>(std::move(tree));

    auto buffer = traverser(MemoryBuffer(data.begin(), data.begin() + 1, VisitedIndices{0, 1}, std::size_t{1}));

    ASSERT_EQ(buffer.size(), 1u);
    EXPECT_EQ(buffer.closest_index(), 2u);

    buffer.update(0, 0.0F);
    EXPECT_EQ(buffer.closest_index(), 2u) << "sample 0 is visited";

    const auto copy = buffer;
    auto       moved_copy(std::move(buffer));
    moved_copy.update(1, 0.0F);
    EXPECT_EQ(moved_copy.closest_index(), 2u) << "sample 1 is visited";
    EXPECT_EQ(copy.closest_index(), 2u);
}

// The visited set can be any set type: the buffer's CRTP base must be the buffer itself, or the base reads a
// buffer whose visited set is a `std::unordered_set` from an object whose set is a `std::set`.
TEST(WithMemoryTest, AnOrderedVisitedSetIsRead) {
    using OrderedVisitedIndices = std::set<std::size_t>;
    using OrderedMemoryBuffer   = ffcl::search::buffer::
        WithMemory<DistancesIt, ffcl::datastruct::bounds::UnboundedBallView<DistancesIt>, OrderedVisitedIndices>;

    auto data    = std::vector<dType>{0, 1, 2, 3, 4};
    auto indices = ffcl::fixtures::make_indices(data.size());
    auto tree    = ffcl::fixtures::make_kdtree(data, indices, std::size_t{1}, std::size_t{1});

    const auto traverser = ffcl::search::SingleTreeTraverser<decltype(tree)>(std::move(tree));

    const auto visited = OrderedVisitedIndices{0, 1};
    auto       buffer  = traverser(OrderedMemoryBuffer(data.begin(), data.begin() + 1, visited, std::size_t{2}));

    auto found = buffer.indices();
    std::sort(found.begin(), found.end());
    EXPECT_EQ(found, (std::vector<std::size_t>{2, 3}));
    EXPECT_EQ(buffer.closest_index(), 2u);
}

// A capacity is an integral value and keeps the default visited set type; a visited set gives its own type,
// whether it is an lvalue or an rvalue; a pair of iterators over indices fills a default set.
TEST(WithMemoryTest, TheDeductionGuidesTellACapacityFromAVisitedSet) {
    using ffcl::search::buffer::WithMemory;
    using OrderedVisitedIndices = std::set<std::size_t>;
    using OrderedMemoryBuffer   = ffcl::search::buffer::
        WithMemory<DistancesIt, ffcl::datastruct::bounds::UnboundedBallView<DistancesIt>, OrderedVisitedIndices>;

    auto              query          = make_query();
    auto              visited        = VisitedIndices{1};
    auto              ordered        = OrderedVisitedIndices{1};
    const auto        visited_vector = std::vector<std::size_t>{1, 2};
    std::size_t       capacity       = 4;
    const std::size_t const_capacity = 4;

    auto from_rvalue_capacity      = WithMemory(query.begin(), query.end(), std::size_t{4});
    auto from_lvalue_capacity      = WithMemory(query.begin(), query.end(), capacity);
    auto from_const_capacity       = WithMemory(query.begin(), query.end(), const_capacity);
    auto from_int_capacity         = WithMemory(query.begin(), query.end(), 4);
    auto from_visited              = WithMemory(query.begin(), query.end(), visited);
    auto from_visited_and_capacity = WithMemory(query.begin(), query.end(), visited, capacity);
    auto from_moved_visited        = WithMemory(query.begin(), query.end(), VisitedIndices{1});
    auto from_ordered              = WithMemory(query.begin(), query.end(), ordered, capacity);
    auto from_visited_range = WithMemory(query.begin(), query.end(), visited_vector.begin(), visited_vector.end());
    auto from_visited_range_and_cap =
        WithMemory(query.begin(), query.end(), visited_vector.begin(), visited_vector.end(), capacity);

    static_assert(std::is_same_v<decltype(from_rvalue_capacity), MemoryBuffer>);
    static_assert(std::is_same_v<decltype(from_lvalue_capacity), MemoryBuffer>);
    static_assert(std::is_same_v<decltype(from_const_capacity), MemoryBuffer>);
    static_assert(std::is_same_v<decltype(from_int_capacity), MemoryBuffer>);
    static_assert(std::is_same_v<decltype(from_visited), MemoryBuffer>);
    static_assert(std::is_same_v<decltype(from_visited_and_capacity), MemoryBuffer>);
    static_assert(std::is_same_v<decltype(from_moved_visited), MemoryBuffer>);
    static_assert(std::is_same_v<decltype(from_ordered), OrderedMemoryBuffer>);
    static_assert(std::is_same_v<decltype(from_visited_range), MemoryBuffer>);
    static_assert(std::is_same_v<decltype(from_visited_range_and_cap), MemoryBuffer>);

    from_visited_range_and_cap.update(1, 1.0F);  // visited
    from_visited_range_and_cap.update(2, 1.0F);  // visited
    from_visited_range_and_cap.update(3, 4.0F);
    EXPECT_EQ(from_visited_range_and_cap.indices(), (std::vector<std::size_t>{3}));

    from_int_capacity.update(1, 1.0F);
    EXPECT_EQ(from_int_capacity.size(), 1u);
}

TEST(WithMemoryTest, CapacityZeroKeepsNothing) {
    auto query   = make_query();
    auto visited = VisitedIndices{};
    auto buffer  = MemoryBuffer(query.begin(), query.end(), visited, std::size_t{0});

    buffer.update(0, 1.0F);

    EXPECT_TRUE(buffer.empty());
}

}  // namespace
