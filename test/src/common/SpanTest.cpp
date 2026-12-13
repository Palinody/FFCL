// `common::Span`: the C++17 stand-in for `std::span`, used where a callee has to check the size of a caller's
// buffer.

#include "ffcl/common/Span.hpp"

#include <gtest/gtest.h>

#include <cstddef>
#include <vector>

namespace {

using ffcl::common::Span;

TEST(SpanTest, PointerAndSize) {
    auto       data  = std::vector<int>{1, 2, 3};
    const auto span  = Span<int>{data.data(), data.size()};
    const auto count = static_cast<std::size_t>(span.end() - span.begin());

    EXPECT_EQ(span.data(), data.data());
    EXPECT_EQ(span.size(), 3u);
    EXPECT_EQ(count, 3u);
    EXPECT_FALSE(span.empty());
    EXPECT_EQ(span[2], 3);
}

TEST(SpanTest, AContainerConvertsImplicitly) {
    auto       data = std::vector<int>{4, 5};
    const auto span = Span<int>{data};

    EXPECT_EQ(span.size(), 2u);
    EXPECT_EQ(span[0], 4);
}

TEST(SpanTest, AConstContainerGivesAConstSpan) {
    const auto data = std::vector<int>{4, 5};
    const auto span = Span<const int>{data};

    static_assert(std::is_same_v<decltype(span.data()), const int*>);
    EXPECT_EQ(span.size(), 2u);
    EXPECT_EQ(span[1], 5);
}

// A mutable buffer converts to a read-only view of it, which is how a label buffer is checked.
TEST(SpanTest, AMutableSpanConvertsToAConstOne) {
    auto       data  = std::vector<int>{6, 7};
    auto       span  = Span<int>{data};
    const auto other = Span<const int>{span};

    EXPECT_EQ(other.data(), data.data());
    EXPECT_EQ(other.size(), 2u);
}

TEST(SpanTest, DefaultIsEmpty) {
    const auto span = Span<int>{};

    EXPECT_TRUE(span.empty());
    EXPECT_EQ(span.size(), 0u);
    EXPECT_EQ(span.begin(), span.end());
}

}  // namespace
