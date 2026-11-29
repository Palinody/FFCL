#include <gtest/gtest.h>

#include "ffcl/datastruct/vector/SmallVector.hpp"

#include <cstddef>
#include <vector>

namespace {

using SmallVectorType = ffcl::datastruct::SmallVector<std::size_t, 4>;

// Up to the inline capacity the values live in the object itself, so no heap block is ever requested.
TEST(SmallVectorTest, StaysInlineUpToItsCapacity) {
    auto values = SmallVectorType{};

    EXPECT_EQ(values.capacity(), 4u);
    EXPECT_TRUE(values.empty());

    for (std::size_t index = 0; index < 4; ++index) {
        values.push_back(index);
    }
    EXPECT_EQ(values.size(), 4u);
    EXPECT_EQ(values.capacity(), 4u) << "four values still fit in place";

    values.push_back(4);
    EXPECT_EQ(values.size(), 5u);
    EXPECT_GT(values.capacity(), 4u) << "the fifth value spills to the heap";
}

// Whatever the storage, the values come back in insertion order and are all reachable.
TEST(SmallVectorTest, KeepsInsertionOrderAcrossTheSpill) {
    auto values = SmallVectorType{};

    for (std::size_t index = 0; index < 10; ++index) {
        values.push_back(index * 10);
    }
    ASSERT_EQ(values.size(), 10u);

    for (std::size_t index = 0; index < 10; ++index) {
        EXPECT_EQ(values[index], index * 10);
    }
    EXPECT_EQ(values.front(), 0u);
    EXPECT_EQ(values.back(), 90u);
}

// A copy has to own its values: growing the copy must not touch the original.
TEST(SmallVectorTest, CopyIsIndependentOfItsSource) {
    auto source = SmallVectorType{};
    for (std::size_t index = 0; index < 6; ++index) {
        source.push_back(index);
    }
    auto copy = source;

    copy.push_back(99);

    EXPECT_EQ(source.size(), 6u);
    EXPECT_EQ(copy.size(), 7u);
    EXPECT_EQ(copy.back(), 99u);
}

// Moving a spilled vector hands the heap block over instead of copying it, and leaves the source
// empty and reusable.
TEST(SmallVectorTest, MoveTransfersTheHeapBlock) {
    auto source = SmallVectorType{};
    for (std::size_t index = 0; index < 8; ++index) {
        source.push_back(index);
    }
    const auto* source_data = source.data();

    auto moved = std::move(source);

    EXPECT_EQ(moved.size(), 8u);
    EXPECT_EQ(moved.data(), source_data) << "the heap block is handed over, not copied";
    EXPECT_TRUE(source.empty());
    EXPECT_EQ(source.capacity(), 4u) << "the moved-from vector is back to its inline storage";

    source.push_back(1);
    EXPECT_EQ(source.size(), 1u);
}

TEST(SmallVectorTest, AssignsFromARangeAndFromAVector) {
    const auto source = std::vector<std::size_t>{3, 1, 4, 1, 5, 9};

    auto from_range  = SmallVectorType{source.begin(), source.end()};
    auto from_vector = SmallVectorType{source};

    EXPECT_EQ(from_range, from_vector);
    EXPECT_EQ(from_range.size(), source.size());
    EXPECT_TRUE(std::equal(from_range.begin(), from_range.end(), source.begin()));
}

TEST(SmallVectorTest, ReserveAndResize) {
    auto values = SmallVectorType{};

    values.reserve(10);
    EXPECT_GE(values.capacity(), 10u);
    EXPECT_TRUE(values.empty()) << "reserve does not create values";

    values.resize(3);
    EXPECT_EQ(values.size(), 3u);
    EXPECT_EQ(values[2], 0u) << "resize value-initialises";

    values.resize(1);
    EXPECT_EQ(values.size(), 1u);

    values.clear();
    EXPECT_TRUE(values.empty());
}

}  // namespace

int main(int argc, char** argv) {
    testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
