#include <gtest/gtest.h>

#include "ffcl/datastruct/UnionFind.hpp"
#include "ffcl/datastruct/bounds/Box.hpp"
#include "ffcl/search/buffer/WithUnionFind.hpp"

#include <array>
#include <cstddef>
#include <span>

namespace {

// A buffer with room left can be improved by any box. Until it is full its furthest ranking is the unreachable
// sentinel, the type's largest value, and over integer features the union-find comparison would square it.
TEST(WithUnionFindTest, ABufferWithRoomLeftCanBeImprovedByAnyBox) {
    using SegmentType = ffcl::datastruct::bounds::Segment<int>;

    const auto query      = std::array<int, 2>{0, 0};
    const auto union_find = ffcl::datastruct::UnionFind<std::size_t>(3);

    auto buffer =
        ffcl::search::buffer::WithUnionFind(std::span<const int, 2>(query), union_find, std::size_t{0}, std::size_t{2});

    const auto box = ffcl::datastruct::bounds::Box<int, 2>{SegmentType(1000, 1001), SegmentType(1000, 1001)};

    EXPECT_TRUE(buffer.can_improve(box)) << "an empty buffer";
    buffer.update(1, 4);
    EXPECT_TRUE(buffer.can_improve(box)) << "one candidate, room for two";
    buffer.update(2, 9);
    EXPECT_FALSE(buffer.can_improve(box)) << "a full buffer whose candidates are all closer than the box";
}

}  // namespace

int main(int argc, char** argv) {
    testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
