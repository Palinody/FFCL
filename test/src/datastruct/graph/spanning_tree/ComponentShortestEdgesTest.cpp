#include <gtest/gtest.h>

#include "ffcl/datastruct/graph/spanning_tree/ComponentShortestEdges.hpp"

#include <cstddef>
#include <limits>
#include <vector>

namespace {

using Reducer = ffcl::datastruct::mst::ComponentShortestEdges<std::size_t, float>;

auto make_edge(std::size_t index_1, std::size_t index_2, float distance) {
    return ffcl::datastruct::mst::make_edge(index_1, index_2, distance);
}

TEST(ComponentShortestEdgesTest, StartsEmpty) {
    const auto reducer = Reducer(4);

    EXPECT_TRUE(reducer.empty());
    EXPECT_TRUE(reducer.components().empty());
    EXPECT_TRUE(reducer.edges().empty());
}

TEST(ComponentShortestEdgesTest, KeepsTheLightestEdgeOfAComponent) {
    auto reducer = Reducer(4);

    reducer.offer(2, make_edge(std::size_t{2}, std::size_t{0}, 5.0f));
    reducer.offer(2, make_edge(std::size_t{2}, std::size_t{1}, 1.5f));
    reducer.offer(2, make_edge(std::size_t{2}, std::size_t{3}, 9.0f));

    ASSERT_EQ(reducer.size(), std::size_t{1});
    EXPECT_EQ(reducer.components().front(), std::size_t{2});
    EXPECT_FLOAT_EQ(std::get<2>(reducer.edge(2)), 1.5f);
    EXPECT_EQ(std::get<1>(reducer.edge(2)), std::size_t{1});
}

TEST(ComponentShortestEdgesTest, ListsEveryComponentThatWasOfferedAnEdgeOnce) {
    auto reducer = Reducer(4);

    reducer.offer(3, make_edge(std::size_t{3}, std::size_t{0}, 2.0f));
    reducer.offer(1, make_edge(std::size_t{1}, std::size_t{0}, 1.0f));
    reducer.offer(3, make_edge(std::size_t{3}, std::size_t{2}, 0.5f));

    EXPECT_EQ(reducer.components(), (std::vector<std::size_t>{3, 1}));
    EXPECT_TRUE(reducer.has_edge(3));
    EXPECT_FALSE(reducer.has_edge(0));
}

// An infinite or NaN weight (non-finite samples with FFCL_VALIDATE_INPUT off) is not an edge: the component
// must stay without one rather than list the infinity sentinel, whose endpoints are not sample indices.
TEST(ComponentShortestEdgesTest, AnInfiniteOrNaNWeightIsNotAnEdge) {
    auto reducer = Reducer(4);

    reducer.offer(0, make_edge(std::size_t{0}, std::size_t{1}, std::numeric_limits<float>::quiet_NaN()));
    reducer.offer(1, make_edge(std::size_t{1}, std::size_t{0}, std::numeric_limits<float>::infinity()));

    EXPECT_TRUE(reducer.empty());
    EXPECT_FALSE(reducer.has_edge(0));
    EXPECT_FALSE(reducer.has_edge(1));
    EXPECT_TRUE(reducer.edges().empty());

    reducer.offer(0, make_edge(std::size_t{0}, std::size_t{2}, 3.0f));

    EXPECT_EQ(reducer.components(), (std::vector<std::size_t>{0}));
    EXPECT_EQ(std::get<1>(reducer.edge(0)), std::size_t{2});
}

TEST(ComponentShortestEdgesTest, ClearForgetsEveryCandidate) {
    auto reducer = Reducer(4);

    reducer.offer(0, make_edge(std::size_t{0}, std::size_t{1}, 1.0f));
    reducer.offer(2, make_edge(std::size_t{2}, std::size_t{3}, 2.0f));
    reducer.clear();

    EXPECT_TRUE(reducer.empty());
    EXPECT_FALSE(reducer.has_edge(0));
    EXPECT_FALSE(reducer.has_edge(2));
}

TEST(ComponentShortestEdgesTest, EdgesFollowTheComponentOrder) {
    auto reducer = Reducer(4);

    reducer.offer(1, make_edge(std::size_t{1}, std::size_t{0}, 1.0f));
    reducer.offer(3, make_edge(std::size_t{3}, std::size_t{0}, 3.0f));

    const auto edges = reducer.edges();

    ASSERT_EQ(edges.size(), std::size_t{2});
    EXPECT_EQ(std::get<0>(edges[0]), std::size_t{1});
    EXPECT_EQ(std::get<0>(edges[1]), std::size_t{3});
}

}  // namespace
