#include <gtest/gtest.h>

#include "ffcl/datastruct/bounds/Ball.hpp"
#include "ffcl/search/SingleTreeTraverser.hpp"
#include "ffcl/search/buffer/WithMemory.hpp"

#include "base_fixtures/ClusteringFixtures.hpp"

#include <cstddef>
#include <set>
#include <span>
#include <type_traits>
#include <unordered_set>
#include <utility>
#include <vector>

namespace {

namespace Fixture = ffcl::fixtures;

// samples 0, 1, 2, 3, 4 on a line
auto make_searcher(std::vector<float>& data, std::vector<std::size_t>& indices) {
    auto tree = Fixture::make_kdtree(data, indices, 1, 1);
    return ffcl::search::SingleTreeTraverser<decltype(tree)>(std::move(tree));
}

// A buffer that owns its visited set reads its own copy after every copy and move: the traverser takes the
// buffer by value and returns it, so a reference to the set of the object it was moved from would dangle.
TEST(WithMemoryTest, AnOwnedVisitedSetIsReadAfterTheBufferIsMoved) {
    auto data     = std::vector<float>{0.0F, 1.0F, 2.0F, 3.0F, 4.0F};
    auto indices  = Fixture::make_indices(data.size());
    auto searcher = make_searcher(data, indices);

    auto buffer =
        searcher(ffcl::search::buffer::WithMemory(ffcl::datastruct::bounds::UnboundedBall(searcher.features(0)),
                                                  std::unordered_set<std::size_t>{0, 1},
                                                  std::size_t{1}));
    ASSERT_EQ(buffer.size(), 1u);
    EXPECT_EQ(buffer.closest_index(), 2u);

    // the returned buffer still skips the visited samples, and so do its copies and moves
    buffer.update(1, 0.0F);
    EXPECT_EQ(buffer.closest_index(), 2u);

    auto copy = buffer;
    copy.update(0, 0.0F);
    EXPECT_EQ(copy.closest_index(), 2u);

    auto moved = std::move(copy);
    moved.update(1, 0.0F);
    EXPECT_EQ(moved.closest_index(), 2u);
}

// Any visited set type works through the traverser, and a capacity is deduced as a capacity.
TEST(WithMemoryTest, AnyVisitedSetTypeAndADeducedCapacity) {
    auto data     = std::vector<float>{0.0F, 1.0F, 2.0F, 3.0F, 4.0F};
    auto indices  = Fixture::make_indices(data.size());
    auto searcher = make_searcher(data, indices);

    const auto ball = ffcl::datastruct::bounds::UnboundedBall(searcher.features(0));

    const auto visited = std::set<std::size_t>{0, 1, 2};
    const auto ordered = searcher(ffcl::search::buffer::WithMemory(ball, visited, 1));
    ASSERT_EQ(ordered.size(), 1u);
    EXPECT_EQ(ordered.closest_index(), 3u);

    const auto owned = searcher(ffcl::search::buffer::WithMemory(ball, std::set<std::size_t>{0}, 2));
    EXPECT_EQ(owned.size(), 2u);

    // a literal capacity is a capacity, not a visited set
    using CapacityBuffer = decltype(ffcl::search::buffer::WithMemory(ball, 4));
    static_assert(
        std::is_same_v<CapacityBuffer, ffcl::search::buffer::WithMemory<std::remove_cvref_t<decltype(ball)>>>);
    EXPECT_EQ(searcher(ffcl::search::buffer::WithMemory(ball, 4)).size(), 4u);
}

}  // namespace

int main(int argc, char** argv) {
    testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
