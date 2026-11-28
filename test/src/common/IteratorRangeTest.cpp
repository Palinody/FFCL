#include <gtest/gtest.h>

#include "ffcl/common/IteratorRange.hpp"

#include <cstddef>
#include <numeric>
#include <vector>

namespace {

// A range over a vector iterates exactly the elements of the vector.
TEST(IteratorRangeTest, IteratesTheRangeItWasBuiltFrom) {
    auto values = std::vector<int>{3, 1, 4, 1, 5, 9, 2, 6};

    const auto range = ffcl::common::IteratorRange{values.begin() + 1, values.begin() + 5};

    ASSERT_EQ(range.size(), 4u);
    EXPECT_FALSE(range.empty());
    EXPECT_EQ(range.front(), 1);
    EXPECT_EQ(range.back(), 5);

    auto sum = 0;
    for (const auto value : range) {
        sum += value;
    }
    EXPECT_EQ(sum, 1 + 4 + 1 + 5);

    EXPECT_EQ(range[0], 1);
    EXPECT_EQ(range[3], 5);
}

// An empty range is a valid range: begin equals end and a range-for runs zero times.
TEST(IteratorRangeTest, EmptyRangeIsValid) {
    auto values = std::vector<int>{1, 2, 3};

    const auto range = ffcl::common::IteratorRange{values.begin() + 1, values.begin() + 1};

    EXPECT_TRUE(range.empty());
    EXPECT_EQ(range.size(), 0u);
    EXPECT_EQ(range.begin(), range.end());

    auto count = std::size_t{0};
    for ([[maybe_unused]] const auto value : range) {
        ++count;
    }
    EXPECT_EQ(count, 0u);
}

// The two iterators stay reachable for the algorithms that take them separately.
TEST(IteratorRangeTest, KeepsItsTwoIterators) {
    auto values = std::vector<int>(10);
    std::iota(values.begin(), values.end(), 0);

    const auto range = ffcl::common::IteratorRange{values.begin(), values.end()};

    EXPECT_EQ(range.first(), values.begin());
    EXPECT_EQ(range.last(), values.end());
    EXPECT_EQ(std::distance(range.first(), range.last()), 10);
}

// A range of a range is a range: the type works for any iterator pair the library passes around.
TEST(IteratorRangeTest, WorksForConstAndSubRanges) {
    auto       values = std::vector<double>{1.0, 2.0, 3.0, 4.0};
    const auto range  = ffcl::common::IteratorRange{values.cbegin(), values.cend()};

    auto total = 0.0;
    for (const auto value : range) {
        total += value;
    }
    EXPECT_DOUBLE_EQ(total, 10.0);

    const auto inner = ffcl::common::IteratorRange{range.begin() + 1, range.end() - 1};
    EXPECT_EQ(inner.size(), 2u);
    EXPECT_DOUBLE_EQ(inner.front(), 2.0);
    EXPECT_DOUBLE_EQ(inner.back(), 3.0);
}

}  // namespace
