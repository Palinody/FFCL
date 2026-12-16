// `common::Span`: the C++17 stand-in for `std::span`, used where a callee has to check the size of a caller's
// buffer.

#include "ffcl/common/Span.hpp"

#include <gtest/gtest.h>

#include <cstddef>
#include <type_traits>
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

struct Base {
    int id;
};

struct Derived : Base {
    int extra;
};

// As for `std::span`, a buffer converts only by adding qualifiers: a span of a base class over an array of a
// derived one would index it with the base's size and read the wrong elements.
TEST(SpanTest, ADerivedBufferDoesNotConvertToABaseSpan) {
    EXPECT_FALSE((std::is_constructible_v<Span<Base>, std::vector<Derived>&>));
    EXPECT_FALSE((std::is_convertible_v<std::vector<Derived>&, Span<Base>>));
    EXPECT_FALSE((std::is_constructible_v<Span<Base>, Derived*, std::size_t>));
    EXPECT_FALSE((std::is_constructible_v<Span<const Base>, const std::vector<Derived>&>));

    EXPECT_TRUE((std::is_constructible_v<Span<Base>, std::vector<Base>&>));
    EXPECT_TRUE((std::is_constructible_v<Span<const Base>, std::vector<Base>&>));
    EXPECT_TRUE((std::is_constructible_v<Span<const Base>, Base*, std::size_t>));
    EXPECT_TRUE((std::is_constructible_v<Span<Base>, std::nullptr_t, std::size_t>));
}

TEST(SpanTest, DefaultIsEmpty) {
    const auto span = Span<int>{};

    EXPECT_TRUE(span.empty());
    EXPECT_EQ(span.size(), 0u);
    EXPECT_EQ(span.begin(), span.end());
}

}  // namespace
