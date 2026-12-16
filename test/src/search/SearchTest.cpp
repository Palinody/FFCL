#include <gtest/gtest.h>

#include "ffcl/search/ClosestPairOfSamples.hpp"
#include "ffcl/search/DualTreeTraverser.hpp"
#include "ffcl/search/SingleTreeTraverser.hpp"
#include "ffcl/search/buffer/Unsorted.hpp"
#include "ffcl/search/buffer/WithMemory.hpp"
#include "ffcl/search/buffer/WithUnionFind.hpp"

#include "base_fixtures/ClusteringFixtures.hpp"

#include <algorithm>
#include <cmath>
#include <span>
#include <type_traits>
#include <unordered_set>
#include <utility>
#include <vector>

namespace {

using dType = float;

namespace Fixture = ffcl::fixtures;

// The fixture is two squares: (0,0) (1,0) (0,1) (.5,.5) and the same shape at (9,9).
//
// The nearest neighbour of (0,0) is (1,0) or (0,1), both at distance 1; both are acceptable, so the
// assertions below check the distance rather than the index.
TEST(SearchTest, UniTreeKnnFindsTheNearestNeighbour) {
    auto&      data       = Fixture::two_blobs();
    const auto n_features = std::size_t{2};

    auto indices = Fixture::make_indices(data.size() / n_features);
    auto tree    = Fixture::make_kdtree(data, indices, n_features);

    auto searcher = ffcl::search::SingleTreeTraverser<decltype(tree)>(std::move(tree));

    constexpr std::size_t kQueryIndex = 0;

    auto buffer = searcher(ffcl::search::buffer::Unsorted(searcher.features(kQueryIndex), std::size_t{2}));

    // the buffer holds the query itself (distance 0) and the nearest neighbour, which is the centre
    // of the square at distance sqrt(0.5) rather than a corner at distance 1
    ASSERT_EQ(buffer.size(), 2u);
    EXPECT_NEAR(buffer.closest_distance(), 0.0f, 1e-5f);
    EXPECT_NEAR(buffer.furthest_distance(), std::sqrt(dType{0.5f}), 1e-5f);
    EXPECT_NE(buffer.furthest_index(), kQueryIndex);
}

// A ball bound of radius 1.5 around (0,0) only reaches the other points of the first square.
TEST(SearchTest, RadiusSearchOnlyReturnsSamplesInsideTheBall) {
    auto&      data       = Fixture::two_blobs();
    const auto n_features = std::size_t{2};

    auto indices = Fixture::make_indices(data.size() / n_features);
    auto tree    = Fixture::make_kdtree(data, indices, n_features);

    auto searcher = ffcl::search::SingleTreeTraverser<decltype(tree)>(std::move(tree));

    constexpr std::size_t kQueryIndex = 0;
    constexpr auto        kRadius     = dType{1.5f};

    auto buffer = searcher(
        ffcl::search::buffer::Unsorted(ffcl::datastruct::bounds::Ball(searcher.features(kQueryIndex), kRadius)));

    // (0,0) itself, (1,0), (0,1) and (.5,.5): everything of the first square, nothing of the second
    EXPECT_EQ(buffer.size(), 4u);

    for (const auto& index : buffer.indices()) {
        EXPECT_LT(index, 4u) << "sample " << index << " belongs to the second square";
    }
    for (const auto& distance : buffer.distances()) {
        EXPECT_LE(distance, kRadius);
    }
}

// WithMemory must skip the samples whose index is in the visited set.
TEST(SearchTest, WithMemoryBufferSkipsVisitedSamples) {
    auto&      data       = Fixture::two_blobs();
    const auto n_features = std::size_t{2};

    auto indices = Fixture::make_indices(data.size() / n_features);
    auto tree    = Fixture::make_kdtree(data, indices, n_features);

    auto searcher = ffcl::search::SingleTreeTraverser<decltype(tree)>(std::move(tree));

    constexpr std::size_t kQueryIndex = 0;

    // visit the query itself and its two nearest neighbours
    const auto visited = std::unordered_set<std::size_t>{0, 1, 2};

    auto buffer = searcher(
        ffcl::search::buffer::WithMemory(ffcl::datastruct::bounds::UnboundedBall(searcher.features(kQueryIndex)),
                                         visited,
                                         std::size_t{1}));

    ASSERT_EQ(buffer.size(), 1u);
    EXPECT_EQ(visited.count(buffer.closest_index()), 0u) << "a visited sample was returned";
    EXPECT_NEAR(buffer.closest_distance(), std::sqrt(dType{0.5f}), 1e-4f);  // (0,0) -> (.5,.5)
}

// WithUnionFind must skip the samples that belong to the query's component.
TEST(SearchTest, WithUnionFindBufferSkipsSameComponentSamples) {
    auto&      data       = Fixture::two_blobs();
    const auto n_features = std::size_t{2};

    const auto n_samples = data.size() / n_features;

    auto indices = Fixture::make_indices(n_samples);
    auto tree    = Fixture::make_kdtree(data, indices, n_features);

    auto searcher = ffcl::search::SingleTreeTraverser<decltype(tree)>(std::move(tree));

    // put the whole first square in one component
    auto union_find = ffcl::datastruct::UnionFind<std::size_t>(n_samples);

    union_find.merge(std::size_t{0}, std::size_t{1});
    union_find.merge(std::size_t{0}, std::size_t{2});
    union_find.merge(std::size_t{0}, std::size_t{3});

    constexpr std::size_t kQueryIndex = 0;

    auto buffer = searcher(ffcl::search::buffer::WithUnionFind(searcher.features(kQueryIndex),
                                                               union_find,
                                                               union_find.find(kQueryIndex),
                                                               std::size_t{1}));

    ASSERT_EQ(buffer.size(), 1u);
    EXPECT_GE(buffer.closest_index(), 4u) << "a sample of the query's own component was returned";
    EXPECT_NEAR(buffer.closest_distance(), std::sqrt(dType{2 * 9 * 9}), 1e-3f);  // (0,0) -> (9,9)
}

// The dual-tree traversal is the accelerated path of the Boruvka step: on a fixture this small it must agree
// with the brute-force answer. The two squares are two components, and the shortest edge out of each is the
// bridge between them, whatever the leaf size.
TEST(SearchTest, DualTreeShortestEdgeMatchesTheBruteForce) {
    auto&      data       = Fixture::two_blobs();
    const auto n_features = std::size_t{2};
    const auto n_samples  = data.size() / n_features;

    // disjoint sets: over a single set the brute force would pair a sample with itself
    auto query_indices     = Fixture::make_indices(4);
    auto reference_indices = std::vector<std::size_t>{4, 5, 6, 7};

    const auto brute_force =
        ffcl::search::algorithms::simple_dual_set_shortest_edge(std::span<const std::size_t>(query_indices),
                                                                ffcl::make_samples_view(data, n_features),
                                                                std::span<const std::size_t>(reference_indices),
                                                                ffcl::make_samples_view(data, n_features));

    // the closest cross-square pair is (.5,.5) -> (9,9) at sqrt(144.5)
    ASSERT_NEAR(std::get<2>(brute_force), 12.020815280171307, 1e-4);

    auto union_find = ffcl::datastruct::UnionFind<std::size_t>(n_samples);
    for (std::size_t sample_index = 1; sample_index < 4; ++sample_index) {
        union_find.merge(std::size_t{0}, sample_index);
        union_find.merge(std::size_t{4}, sample_index + 4);
    }
    // zero core distances: the mutual reachability distance is the distance itself
    const auto squared_core_distances = std::vector<dType>(n_samples, dType{0});

    for (const std::size_t bucket_size : {1u, 2u, 8u}) {
        auto indices = Fixture::make_indices(n_samples);
        auto tree    = Fixture::make_kdtree(data, indices, n_features, bucket_size);

        const auto traverser = ffcl::search::DualTreeTraverser<decltype(tree)>(std::move(tree));

        // the edge weights are squared distances
        const auto edges = traverser.dtt_shortest_edge(traverser.indexer(), union_find, squared_core_distances.data());

        ASSERT_EQ(edges.size(), 2u) << "bucket size " << bucket_size;
        for (const auto& edge : edges) {
            EXPECT_NE(std::get<0>(edge) < 4, std::get<1>(edge) < 4) << "bucket size " << bucket_size;
            EXPECT_NEAR(std::sqrt(std::get<2>(edge)), std::get<2>(brute_force), 1e-4) << "bucket size " << bucket_size;
        }
    }
}

// Integer features are ranked by the squared Manhattan distance, so the leaf scan's compile-time
// dimension has to follow the feature type and not assume a Euclidean one.
TEST(SearchTest, IntegerFeaturesAreRankedByTheSquaredManhattanDistance) {
    using IntegerType = std::int32_t;

    // one feature, so the Manhattan and the Euclidean distance coincide and the expected index is
    // unambiguous
    auto data    = std::vector<IntegerType>{0, 3, 10, 25, 4};
    auto indices = Fixture::make_indices(data.size());

    auto tree = Fixture::make_kdtree(data, indices, std::size_t{1});

    auto searcher = ffcl::search::SingleTreeTraverser<decltype(tree)>(std::move(tree));

    auto buffer = searcher(ffcl::search::buffer::Unsorted(searcher.features(0), std::size_t{3}));

    // the query is sample 0 (value 0): itself, then 3 and 4
    ASSERT_EQ(buffer.size(), 3u);
    EXPECT_EQ(buffer.closest_index(), 0u);
    EXPECT_EQ(buffer.closest_distance(), 0);

    const auto distances = buffer.distances();
    ASSERT_EQ(distances.size(), 3u);
    EXPECT_EQ(distances[0], 0);
    EXPECT_EQ(distances[1], 3);
    EXPECT_EQ(distances[2], 4);
}

// The same searches through a view whose feature count is a compile-time constant give the same answers.
TEST(SearchTest, StaticFeatureExtentGivesTheSameNeighbours) {
    auto dynamic_data = Fixture::uniform_samples(500, 3);
    auto static_data  = dynamic_data;

    auto indices_dynamic = Fixture::make_indices(500);
    auto indices_static  = Fixture::make_indices(500);

    auto dynamic_searcher =
        ffcl::search::SingleTreeTraverser(Fixture::make_kdtree(dynamic_data, indices_dynamic, 3, 16));
    auto static_searcher =
        ffcl::search::SingleTreeTraverser(Fixture::make_kdtree<3>(static_data, indices_static, 3, 16));

    static_assert(std::same_as<decltype(static_searcher.features(0)), std::span<const float, 3>>);

    for (std::size_t query = 0; query < 500; query += 7) {
        auto dynamic_buffer =
            dynamic_searcher(ffcl::search::buffer::Unsorted(dynamic_searcher.features(query), std::size_t{6}));
        auto static_buffer =
            static_searcher(ffcl::search::buffer::Unsorted(static_searcher.features(query), std::size_t{6}));

        auto dynamic_distances = dynamic_buffer.distances();
        auto static_distances  = static_buffer.distances();
        std::ranges::sort(dynamic_distances);
        std::ranges::sort(static_distances);
        ASSERT_EQ(dynamic_distances, static_distances) << "query " << query;

        const auto radius       = 0.2F;
        auto       dynamic_ball = dynamic_searcher(
            ffcl::search::buffer::Unsorted(ffcl::datastruct::bounds::Ball(dynamic_searcher.features(query), radius)));
        auto static_ball = static_searcher(
            ffcl::search::buffer::Unsorted(ffcl::datastruct::bounds::Ball(static_searcher.features(query), radius)));
        auto dynamic_indices = dynamic_ball.indices();
        auto static_indices  = static_ball.indices();
        std::ranges::sort(dynamic_indices);
        std::ranges::sort(static_indices);
        ASSERT_EQ(dynamic_indices, static_indices) << "query " << query;
    }
}

// SingleTreeTraverser and DualTreeTraverser constrain their indexer parameter with the tree_indexer concept, like
// the rest of the branch. A type without the indexer interface is rejected at the template boundary.
TEST(SearchTest, IndexerParameterIsConstrained) {
    using SamplesType = decltype(ffcl::make_samples_view(std::declval<std::vector<dType>&>(), 2));
    using IndexerType = ffcl::datastruct::KDTree<std::span<std::size_t>, SamplesType>;

    static_assert(ffcl::search::tree_indexer<IndexerType>);
    static_assert(!ffcl::search::tree_indexer<int>);
    SUCCEED();
}

// A k-NN query with k = 0 asks for nothing. Capacity zero used to mean "no limit", so it returned every sample.
TEST(SearchTest, ZeroCapacityKnnReturnsNoNeighbour) {
    auto&      data       = Fixture::two_blobs();
    const auto n_features = std::size_t{2};

    auto indices  = Fixture::make_indices(data.size() / n_features);
    auto tree     = Fixture::make_kdtree(data, indices, n_features);
    auto searcher = ffcl::search::SingleTreeTraverser<decltype(tree)>(std::move(tree));

    auto buffer = searcher(ffcl::search::buffer::Unsorted(searcher.features(0), std::size_t{0}));

    EXPECT_TRUE(buffer.empty());
    EXPECT_EQ(buffer.size(), 0u);
}

}  // namespace
