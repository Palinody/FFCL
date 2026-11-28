#include <gtest/gtest.h>

#include "ffcl/datastruct/ConcurrentUnionFind.hpp"

#include <numeric>
#include <vector>

namespace {

using UnionFind = ffcl::datastruct::ConcurrentUnionFind<std::size_t>;

TEST(ConcurrentUnionFindTest, EveryElementStartsAsItsOwnComponent) {
    const auto union_find = UnionFind(5);

    for (std::size_t index = 0; index < 5; ++index) {
        EXPECT_EQ(union_find.find(index), index);
    }
}

// The representative is the smallest index of the component, which is what the dense label numbering
// relies on.
TEST(ConcurrentUnionFindTest, TheRepresentativeIsTheSmallestIndex) {
    auto union_find = UnionFind(8);

    union_find.merge(5, 2);
    union_find.merge(7, 5);
    union_find.merge(2, 6);

    for (const auto index : {2u, 5u, 6u, 7u}) {
        EXPECT_EQ(union_find.find(index), std::size_t{2});
    }
    EXPECT_NE(union_find.find(0), union_find.find(2));
}

TEST(ConcurrentUnionFindTest, MergingTheSameComponentIsANoOp) {
    auto union_find = UnionFind(4);

    union_find.merge(1, 3);
    union_find.merge(3, 1);

    EXPECT_EQ(union_find.find(1), union_find.find(3));
}

// Merging a chain in any order must end with one component whose root is the smallest index.
TEST(ConcurrentUnionFindTest, ChainedMergesCollapseToTheSmallestIndex) {
    auto union_find = UnionFind(6);

    union_find.merge(5, 4);
    union_find.merge(4, 3);
    union_find.merge(3, 2);
    union_find.merge(2, 1);

    for (std::size_t index = 1; index < 6; ++index) {
        EXPECT_EQ(union_find.find(index), std::size_t{1});
    }
}

}  // namespace
